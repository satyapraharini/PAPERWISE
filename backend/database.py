import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pymongo import MongoClient, ReturnDocument
from pymongo.collection import Collection

load_dotenv(Path(__file__).resolve().with_name(".env"))

_client: MongoClient | None = None


class DatabaseConfigurationError(Exception):
    """Raised when the MongoDB connection string is missing."""


def check_database_configuration() -> None:
    """Fail early if no MongoDB connection string has been configured."""
    uri = os.getenv("MONGODB_URI", "").strip()
    if not uri or uri == "your_mongodb_connection_string":
        raise DatabaseConfigurationError(
            "MongoDB is not configured. Add MONGODB_URI to backend/.env."
        )


def _get_client() -> MongoClient:
    global _client

    check_database_configuration()
    uri = os.environ["MONGODB_URI"].strip()

    if _client is None:
        _client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    return _client


def check_database_connection() -> None:
    _get_client().admin.command("ping")


def _get_collection(name: str) -> Collection:
    return _get_client()["college_assistant"][name]


def ensure_indexes() -> None:
    users = _get_collection("users")
    users.create_index("email_normalized", unique=True)
    users.create_index("created_at")
    _get_collection("sessions").create_index("expires_at", expireAfterSeconds=0)
    _get_collection("sessions").create_index("session_id", unique=True)
    _get_collection("sessions").create_index("user_id")
    _get_collection("password_reset_tokens").create_index(
        "expires_at",
        expireAfterSeconds=0,
    )
    _get_collection("password_reset_tokens").create_index("token_hash", unique=True)
    _get_collection("auth_email_rate_limits").create_index(
        "expires_at",
        expireAfterSeconds=0,
    )
    _get_collection("conversations").create_index(
        [("user_id", 1), ("updated_at", -1)],
    )
    _get_collection("messages").create_index(
        [("conversation_id", 1), ("created_at", 1)],
    )
    _get_collection("documents").create_index(
        [("user_id", 1), ("created_at", -1)],
    )


def create_user(
    name: str,
    email: str,
    password_hash: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    record = {
        "user_id": uuid.uuid4().hex,
        "name": name,
        "email": email,
        "email_normalized": email.lower(),
        "password_hash": password_hash,
        "created_at": now,
        "updated_at": now,
    }
    _get_collection("users").insert_one(record)
    record.pop("_id", None)
    return record


def get_user_by_email(email: str) -> dict[str, Any] | None:
    record = _get_collection("users").find_one(
        {"email_normalized": email.lower()},
        {"_id": 0},
    )
    return record


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    record = _get_collection("users").find_one(
        {"user_id": user_id},
        {"_id": 0},
    )
    return record


def create_session(
    session_id: str,
    user_id: str,
    expires_at: datetime,
) -> None:
    _get_collection("sessions").insert_one(
        {
            "session_id": session_id,
            "user_id": user_id,
            "created_at": datetime.now(timezone.utc),
            "expires_at": expires_at,
        }
    )


def get_session(session_id: str) -> dict[str, Any] | None:
    record = _get_collection("sessions").find_one(
        {"session_id": session_id},
        {"_id": 0},
    )
    if record and isinstance(record.get("expires_at"), datetime):
        expires_at = record["expires_at"]
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= datetime.now(timezone.utc):
            delete_session(session_id)
            return None
    return record


def delete_session(session_id: str) -> int:
    result = _get_collection("sessions").delete_one({"session_id": session_id})
    return result.deleted_count


def delete_user_sessions(user_id: str) -> int:
    result = _get_collection("sessions").delete_many({"user_id": user_id})
    return result.deleted_count


def allow_email_attempt(key: str, purpose: str, limit: int = 3) -> bool:
    now = datetime.now(timezone.utc)
    window = int(now.timestamp() // 3600)
    bucket_id = f"{purpose}:{key}:{window}"
    record = _get_collection("auth_email_rate_limits").find_one_and_update(
        {"_id": bucket_id},
        {
            "$inc": {"count": 1},
            "$setOnInsert": {
                "created_at": now,
                "expires_at": datetime.fromtimestamp((window + 2) * 3600, timezone.utc),
            },
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return bool(record and record.get("count", limit + 1) <= limit)


def discard_password_reset_token(token_hash: str) -> None:
    _get_collection("password_reset_tokens").delete_one(
        {"token_hash": token_hash, "used": False}
    )


def save_password_reset_token(
    user_id: str,
    token_hash: str,
    expires_at: datetime,
) -> None:
    _get_collection("password_reset_tokens").delete_many(
        {"user_id": user_id, "used": False}
    )
    _get_collection("password_reset_tokens").insert_one(
        {
            "user_id": user_id,
            "token_hash": token_hash,
            "expires_at": expires_at,
            "used": False,
            "created_at": datetime.now(timezone.utc),
        }
    )


def consume_password_reset_token(
    token_hash: str,
    new_password_hash: str,
) -> bool:
    now = datetime.now(timezone.utc)
    record = _get_collection("password_reset_tokens").find_one_and_update(
        {
            "token_hash": token_hash,
            "used": False,
            "expires_at": {"$gt": now},
        },
        {"$set": {"used": True, "used_at": now}},
        return_document=ReturnDocument.AFTER,
    )
    if record is None:
        return False
    _get_collection("users").update_one(
        {"user_id": record["user_id"]},
        {"$set": {"password_hash": new_password_hash, "updated_at": now}},
    )
    delete_user_sessions(record["user_id"])
    return True


def save_chat(
    user_id: str,
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    document_ids: list[str],
) -> None:
    """Save a question and its answer with a UTC timestamp."""
    _get_collection("chat_history").insert_one(
        {
            "user_id": user_id,
            "question": question,
            "response": answer,
            "sources": [
                {
                    "source_id": source["source_id"],
                    "document_id": source["document_id"],
                    "filename": source["filename"],
                    "page_number": source["page_number"],
                    "location": source.get("location"),
                    "content_type": source.get("content_type", "text"),
                    "metadata": source.get("metadata", {}),
                }
                for source in sources
            ],
            "document_ids": document_ids,
            "timestamp": datetime.now(timezone.utc),
        }
    )


def get_chat_history(user_id: str) -> list[dict[str, Any]]:
    """Return stored chats from oldest to newest."""
    chats = _get_collection("chat_history").find(
        {"user_id": user_id},
        {
            "_id": 0,
            "question": 1,
            "response": 1,
            "sources": 1,
            "document_ids": 1,
            "timestamp": 1,
        },
    ).sort("timestamp", 1)

    history = []
    for chat in chats:
        timestamp = chat.get("timestamp")
        history.append(
            {
                "question": chat["question"],
                "response": chat["response"],
                "sources": chat.get("sources", []),
                "document_ids": chat.get("document_ids", []),
                "timestamp": (
                    timestamp.isoformat()
                    if isinstance(timestamp, datetime)
                    else None
                ),
            }
        )
    return history


def clear_chat_history(user_id: str) -> int:
    """Delete all stored chats and return the number of deleted records."""
    result = _get_collection("chat_history").delete_many({"user_id": user_id})
    return result.deleted_count


def generate_conversation_title(question: str) -> str:
    title = " ".join(question.strip().split())
    if len(title) <= 48:
        return title
    return title[:45].rstrip() + "..."


def create_conversation(user_id: str, first_question: str) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    record = {
        "conversation_id": uuid.uuid4().hex,
        "user_id": user_id,
        "title": generate_conversation_title(first_question),
        "created_at": now,
        "updated_at": now,
    }
    _get_collection("conversations").insert_one(record)
    record.pop("_id", None)
    return record


def list_conversations(user_id: str, limit: int = 50, skip: int = 0) -> list[dict[str, Any]]:
    records = _get_collection("conversations").find(
        {"user_id": user_id},
        {"_id": 0},
    ).sort("updated_at", -1).skip(skip).limit(limit)
    return [
        {
            **record,
            "created_at": record["created_at"].isoformat() if isinstance(record.get("created_at"), datetime) else None,
            "updated_at": record["updated_at"].isoformat() if isinstance(record.get("updated_at"), datetime) else None,
        }
        for record in records
    ]


def get_conversation(user_id: str, conversation_id: str) -> dict[str, Any] | None:
    record = _get_collection("conversations").find_one(
        {"conversation_id": conversation_id, "user_id": user_id},
        {"_id": 0},
    )
    if record is None:
        return None
    for field in ("created_at", "updated_at"):
        if isinstance(record.get(field), datetime):
            record[field] = record[field].isoformat()
    return record


def rename_conversation(user_id: str, conversation_id: str, title: str) -> bool:
    result = _get_collection("conversations").update_one(
        {"conversation_id": conversation_id, "user_id": user_id},
        {"$set": {"title": title, "updated_at": datetime.now(timezone.utc)}},
    )
    return result.matched_count == 1


def delete_conversation(user_id: str, conversation_id: str) -> bool:
    conversation = _get_collection("conversations").find_one(
        {"conversation_id": conversation_id, "user_id": user_id},
        {"_id": 1},
    )
    if conversation is None:
        return False
    _get_collection("messages").delete_many({"conversation_id": conversation_id, "user_id": user_id})
    _get_collection("conversations").delete_one(
        {"conversation_id": conversation_id, "user_id": user_id}
    )
    return True


def clear_conversations(user_id: str) -> int:
    result = _get_collection("conversations").delete_many({"user_id": user_id})
    _get_collection("messages").delete_many({"user_id": user_id})
    return result.deleted_count


def save_conversation_message(
    user_id: str,
    conversation_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    document_ids: list[str] | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    _get_collection("messages").insert_one(
        {
            "message_id": uuid.uuid4().hex,
            "conversation_id": conversation_id,
            "user_id": user_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "document_ids": document_ids or [],
            "created_at": now,
        }
    )
    _get_collection("conversations").update_one(
        {"conversation_id": conversation_id, "user_id": user_id},
        {"$set": {"updated_at": now}},
    )


def list_conversation_messages(
    user_id: str,
    conversation_id: str,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if get_conversation(user_id, conversation_id) is None:
        return []
    records = _get_collection("messages").find(
        {"conversation_id": conversation_id, "user_id": user_id},
        {"_id": 0},
    ).sort("created_at", 1).limit(limit)
    return [
        {
            **record,
            "created_at": record["created_at"].isoformat() if isinstance(record.get("created_at"), datetime) else None,
        }
        for record in records
    ]


def list_recent_conversation_messages(
    user_id: str,
    conversation_id: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    if limit < 1 or get_conversation(user_id, conversation_id) is None:
        return []
    records = _get_collection("messages").find(
        {"conversation_id": conversation_id, "user_id": user_id},
        {"_id": 0},
    ).sort("created_at", -1).limit(limit)
    return [
        {
            **record,
            "created_at": (
                record["created_at"].isoformat()
                if isinstance(record.get("created_at"), datetime)
                else None
            ),
        }
        for record in reversed(list(records))
    ]


def _serialize_document(document: dict[str, Any]) -> dict[str, Any]:
    document.pop("_id", None)
    created_at = document.get("created_at")
    if isinstance(created_at, datetime):
        document["created_at"] = created_at.isoformat()
    return document


def save_document_metadata(user_id: str, document: dict[str, Any]) -> None:
    record = dict(document)
    record["user_id"] = user_id
    record["created_at"] = datetime.now(timezone.utc)
    _get_collection("documents").insert_one(record)


def list_document_metadata(user_id: str) -> list[dict[str, Any]]:
    records = _get_collection("documents").find(
        {"user_id": user_id},
        {
            "_id": 0,
            "document_id": 1,
            "filename": 1,
            "file_type": 1,
            "file_size": 1,
            "page_count": 1,
            "chunk_count": 1,
            "embedding_model": 1,
            "content_sha256": 1,
            "status": 1,
            "created_at": 1,
            "processing_warnings": 1,
            "vision_image_count": 1,
        },
    ).sort("created_at", -1)
    return [_serialize_document(record) for record in records]


def get_document_metadata(user_id: str, document_id: str) -> dict[str, Any] | None:
    record = _get_collection("documents").find_one(
        {"document_id": document_id, "user_id": user_id},
        {"_id": 0},
    )
    return _serialize_document(record) if record else None


def get_selected_documents(
    user_id: str,
    document_ids: list[str],
) -> list[dict[str, Any]]:
    records = _get_collection("documents").find(
        {
            "document_id": {"$in": document_ids},
            "user_id": user_id,
            "status": "ready",
        },
        {
            "_id": 0,
            "document_id": 1,
            "filename": 1,
            "file_type": 1,
            "status": 1,
        },
    )
    return list(records)


def set_document_status(user_id: str, document_id: str, status: str) -> None:
    _get_collection("documents").update_one(
        {"document_id": document_id, "user_id": user_id},
        {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
    )


def delete_document_metadata(user_id: str, document_id: str) -> int:
    result = _get_collection("documents").delete_one(
        {"document_id": document_id, "user_id": user_id}
    )
    return result.deleted_count
