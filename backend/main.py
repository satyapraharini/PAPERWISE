import asyncio
import concurrent.futures
import hashlib
import json
import logging
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pymongo.errors import (
    DuplicateKeyError,
    OperationFailure,
    PyMongoError,
    ServerSelectionTimeoutError,
)
from starlette.concurrency import run_in_threadpool
from email_validator import EmailNotValidError, validate_email

from auth import (
    create_session_token,
    generate_secure_token,
    get_current_user,
    hash_token,
    hash_password,
    invalidate_session,
    validate_password,
    verify_password,
)

from chatbot import (
    ChatbotConfigurationError,
    ChatbotResponseError,
    generate_answer,
    stream_answer,
)
from database import (
    DatabaseConfigurationError,
    check_database_connection,
    create_user,
    clear_chat_history,
    consume_password_reset_token,
    create_conversation,
    clear_conversations,
    delete_document_metadata,
    delete_conversation,
    discard_password_reset_token,
    allow_email_attempt,
    ensure_indexes,
    get_user_by_email,
    get_conversation,
    get_chat_history,
    get_document_metadata,
    list_document_metadata,
    list_conversation_messages,
    list_recent_conversation_messages,
    list_conversations,
    save_chat,
    save_document_metadata,
    save_password_reset_token,
    save_conversation_message,
    set_document_status,
    rename_conversation,
)
from document_service import process_document, remove_document_files
from embeddings import EmbeddingError
from file_processing import DocumentProcessingError, DocumentTooLargeError
from email_service import (
    EmailDeliveryError,
    password_reset_email,
    send_email,
    validate_email_settings,
)
from pdf_processing import PdfProcessingError, PdfTooLargeError
from rag_service import DocumentSelectionError, prepare_rag_context
from settings import (
    COOKIE_NAME,
    COOKIE_SECURE,
    CSRF_COOKIE_NAME,
    FRONTEND_DIR,
    MAX_PDF_SIZE_BYTES,
    MAX_UPLOAD_SIZE_BYTES,
    FRONTEND_URL,
)
from vector_store import VectorStoreError

DOCUMENT_ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")
MAX_CONVERSATION_CONTEXT_CHARS = 16_000
logger = logging.getLogger(__name__)
_document_upload_locks: dict[tuple[str, str], asyncio.Lock] = {}
_document_upload_lock_users: dict[tuple[str, str], int] = {}
_background_document_tasks: set[asyncio.Task[Any]] = set()
_document_processing_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="paperwise-document",
)

app = FastAPI(title="Paperwise AI Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5501",
        "http://127.0.0.1:5501",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)


@app.middleware("http")
async def csrf_protection(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        path = request.url.path
        public_auth_paths = {
            "/api/auth/register",
            "/api/auth/login",
            "/api/auth/forgot-password",
            "/api/auth/reset-password",
            "/api/auth/csrf",
        }
        if path not in public_auth_paths:
            csrf_cookie = request.cookies.get(CSRF_COOKIE_NAME)
            csrf_header = request.headers.get("X-CSRF-Token")
            if not csrf_cookie or not csrf_header or csrf_cookie != csrf_header:
                return Response(
                    content=json.dumps({"detail": "CSRF validation failed."}),
                    status_code=403,
                    media_type="application/json",
                )
    return await call_next(request)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] = Field(default_factory=list, max_length=20)
    conversation_id: str | None = Field(default=None, max_length=32)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be blank.")
        return value

    @field_validator("document_ids")
    @classmethod
    def document_ids_must_be_valid(cls, values: list[str]) -> list[str]:
        if any(not DOCUMENT_ID_PATTERN.fullmatch(value) for value in values):
            raise ValueError("A selected document identifier is invalid.")
        return list(dict.fromkeys(values))


class SourceReference(BaseModel):
    source_id: str
    document_id: str
    filename: str
    page_number: int
    location: str | None = None
    excerpt: str = ""
    content_type: str = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    response: str
    sources: list[SourceReference]
    timestamp: str
    conversation_id: str


class ChatHistoryRecord(BaseModel):
    question: str
    response: str
    sources: list[SourceReference] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    timestamp: str | None


class HistoryResponse(BaseModel):
    history: list[ChatHistoryRecord]


class ClearHistoryResponse(BaseModel):
    message: str
    deleted_count: int


def _sse_event(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _database_error_detail(error: PyMongoError, fallback: str) -> str:
    if isinstance(error, OperationFailure) and error.code == 8000:
        return (
            "MongoDB Atlas rejected authentication. Check the database user, "
            "password, and URL-encoding in backend/.env."
        )
    if isinstance(error, ServerSelectionTimeoutError):
        if "SSL handshake failed" in str(error):
            return (
                "MongoDB TLS negotiation failed. Check that the Atlas cluster is "
                "healthy and that your network, proxy, antivirus, or firewall is "
                "not interrupting TLS traffic to MongoDB."
            )
        return (
            "MongoDB could not be reached. Confirm the Atlas cluster is running "
            "and your current IP is allowed in Network Access."
        )
    return fallback


class DocumentRecord(BaseModel):
    document_id: str
    filename: str
    file_type: str = "pdf"
    file_size: int
    page_count: int
    chunk_count: int
    embedding_model: str
    status: str
    created_at: str
    processing_warnings: list[str] = Field(default_factory=list)
    vision_image_count: int = 0


class DocumentListResponse(BaseModel):
    documents: list[DocumentRecord]


@app.get("/", include_in_schema=False)
async def frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str | int]:
    return {
        "status": "ok",
        "service": "Paperwise AI Assistant",
        "max_pdf_size_bytes": MAX_PDF_SIZE_BYTES,
        "max_upload_size_bytes": MAX_UPLOAD_SIZE_BYTES,
    }


@app.on_event("startup")
async def startup_indexes() -> None:
    try:
        await run_in_threadpool(check_database_connection)
        await run_in_threadpool(ensure_indexes)
    except (DatabaseConfigurationError, PyMongoError) as error:
        logger.warning("Database initialization could not complete: %s", error)


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=128)
    confirm_password: str = Field(min_length=12, max_length=128)

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name cannot be blank.")
        return value


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):
    user_id: str
    name: str
    email: str


def _email_rate_limit_key(request: Request) -> str:
    client_host = request.client.host if request.client else "unknown"
    return hash_token(client_host)


async def _check_email_rate_limit(request: Request, purpose: str) -> None:
    allowed = await run_in_threadpool(
        allow_email_attempt,
        _email_rate_limit_key(request),
        purpose,
        3,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many email requests. Please wait and try again later.",
        )


@app.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
async def register(request: RegisterRequest) -> dict[str, str]:
    if request.password != request.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match.")

    password_error = validate_password(request.password)
    if password_error:
        raise HTTPException(status_code=400, detail=password_error)

    try:
        validated_email = validate_email(request.email.lower()).normalized
    except EmailNotValidError:
        raise HTTPException(status_code=400, detail="Enter a valid email address.")

    password_hash = hash_password(request.password)
    try:
        await run_in_threadpool(
            create_user,
            request.name.strip(),
            validated_email,
            password_hash,
        )
    except DuplicateKeyError:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists. Sign in or reset your password.",
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "MongoDB is unavailable. Check the Atlas connection and network access.",
            ),
        ) from error

    return {"message": "Account created. You can sign in now."}


@app.post("/api/auth/login")
async def login(request: LoginRequest, response: Response) -> dict[str, Any]:
    try:
        validated_email = validate_email(request.email.lower()).normalized
    except EmailNotValidError:
        raise HTTPException(
            status_code=401,
            detail="Email or password is incorrect.",
        )

    try:
        user = await run_in_threadpool(get_user_by_email, validated_email)
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "MongoDB is unavailable. Check the Atlas connection and network access.",
            ),
        ) from error

    if user is None or not verify_password(request.password, user["password_hash"]):
        raise HTTPException(
            status_code=401,
            detail="Email or password is incorrect.",
        )

    token, expires_at = await run_in_threadpool(create_session_token, user["user_id"])
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        expires=expires_at,
        path="/",
    )
    csrf_token = generate_secure_token()
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        secure=COOKIE_SECURE,
        samesite="lax",
        expires=expires_at,
        path="/",
    )
    return {
        "message": "Signed in.",
        "user": {
            "user_id": user["user_id"],
            "name": user["name"],
            "email": user["email"],
        },
    }


@app.post("/api/auth/logout")
async def logout(
    response: Response,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        await run_in_threadpool(invalidate_session, token)
    response.delete_cookie(COOKIE_NAME, path="/")
    response.delete_cookie(CSRF_COOKIE_NAME, path="/")
    return {"message": "Signed out."}


@app.get("/api/auth/me", response_model=UserResponse)
async def auth_me(user: dict[str, Any] = Depends(get_current_user)) -> UserResponse:
    return UserResponse(
        user_id=user["user_id"],
        name=user["name"],
        email=user["email"],
    )


class EmailRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=48)


@app.get("/api/conversations")
async def conversations(
    limit: int = 50,
    skip: int = 0,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, list[dict[str, Any]]]:
    records = await run_in_threadpool(
        list_conversations,
        user["user_id"],
        limit,
        skip,
    )
    return {"conversations": records}


@app.post("/api/conversations")
async def create_new_conversation(
    request: ChatRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    conversation = await run_in_threadpool(
        create_conversation,
        user["user_id"],
        request.message,
    )
    return conversation


@app.delete("/api/conversations")
async def clear_conversation_history(
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    deleted_count = await run_in_threadpool(
        clear_conversations,
        user["user_id"],
    )
    return {"message": "Conversation history cleared.", "deleted_count": deleted_count}


@app.get("/api/conversations/{conversation_id}")
async def conversation_detail(
    conversation_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    conversation = await run_in_threadpool(
        get_conversation,
        user["user_id"],
        conversation_id,
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    messages = await run_in_threadpool(
        list_conversation_messages,
        user["user_id"],
        conversation_id,
    )
    return {"conversation": conversation, "messages": messages}


@app.patch("/api/conversations/{conversation_id}")
async def rename_conversation_route(
    conversation_id: str,
    request: RenameConversationRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    renamed = await run_in_threadpool(
        rename_conversation,
        user["user_id"],
        conversation_id,
        request.title.strip(),
    )
    if not renamed:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"message": "Conversation renamed."}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation_route(
    conversation_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    deleted = await run_in_threadpool(
        delete_conversation,
        user["user_id"],
        conversation_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"message": "Conversation deleted."}


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=32, max_length=512)
    password: str = Field(min_length=12, max_length=128)
    confirm_password: str = Field(min_length=12, max_length=128)


@app.post("/api/auth/forgot-password")
async def forgot_password(
    request: EmailRequest,
    http_request: Request,
) -> dict[str, str]:
    await _check_email_rate_limit(http_request, "reset")
    try:
        validate_email_settings()
    except EmailDeliveryError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    try:
        user = await run_in_threadpool(get_user_by_email, request.email.lower())
    except (DatabaseConfigurationError, PyMongoError):
        return {
            "message": (
                "If an account exists, we received the reset request. "
                "If no email arrives, check email delivery settings and try again."
            )
        }

    if user is not None:
        token = generate_secure_token()
        token_hash = hash_token(token)
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=15)
        try:
            await run_in_threadpool(
                save_password_reset_token,
                user["user_id"],
                token_hash,
                expires_at,
            )
            reset_url = f"{FRONTEND_URL}/reset-password.html?token={token}"
            subject, html, text = password_reset_email(user["name"], reset_url)
            await run_in_threadpool(send_email, user["email"], subject, html, text)
        except EmailDeliveryError as error:
            logger.error("Password reset email delivery failed: %s", str(error))
            await run_in_threadpool(discard_password_reset_token, token_hash)
            return {
                "message": (
                    "If an account exists, we received the reset request. "
                    "If no email arrives, check email delivery settings and try again."
                )
            }
        except (DatabaseConfigurationError, PyMongoError) as error:
            raise HTTPException(
                status_code=503,
                detail="Password-reset email could not be prepared. Check the database connection.",
            ) from error

    return {
        "message": (
            "If an account exists, we received the reset request. "
            "If no email arrives, check email delivery settings and try again."
        )
    }


@app.post("/api/auth/reset-password")
async def reset_password(request: ResetPasswordRequest) -> dict[str, str]:
    if request.password != request.confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match.")

    password_error = validate_password(request.password)
    if password_error:
        raise HTTPException(status_code=400, detail=password_error)

    try:
        consumed = await run_in_threadpool(
            consume_password_reset_token,
            hash_token(request.token),
            hash_password(request.password),
        )
    except (DatabaseConfigurationError, PyMongoError):
        raise HTTPException(status_code=503, detail="Password reset is temporarily unavailable.")

    if not consumed:
        raise HTTPException(
            status_code=400,
            detail="This reset link is invalid, expired, or has already been used.",
        )
    return {"message": "Password reset successfully. Please sign in again."}


async def _prepare_chat(
    request: ChatRequest,
    user_id: str,
) -> tuple[str | None, list[dict[str, Any]], list[str]]:
    try:
        await run_in_threadpool(check_database_connection)
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "MongoDB is unavailable. Check the Atlas connection and network access.",
            ),
        ) from error

    selected_ids = request.document_ids
    context: str | None = None
    sources: list[dict[str, Any]] = []

    if selected_ids:
        try:
            context, sources, selected_ids = await run_in_threadpool(
                prepare_rag_context,
                user_id,
                request.message,
                selected_ids,
            )
        except DocumentSelectionError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except EmbeddingError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except VectorStoreError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        except PyMongoError as error:
            raise HTTPException(
                status_code=503,
                detail=_database_error_detail(
                    error,
                    "Selected document metadata is unavailable in MongoDB.",
                ),
            ) from error

    return context, sources, selected_ids


async def _save_chat_history(
    request: ChatRequest,
    user_id: str,
    answer: str,
    sources: list[dict[str, Any]],
    selected_ids: list[str],
) -> tuple[str, str]:
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        conversation_id = request.conversation_id
        if conversation_id:
            conversation = await run_in_threadpool(
                get_conversation,
                user_id,
                conversation_id,
            )
            if conversation is None:
                conversation_id = None
        if conversation_id is None:
            conversation = await run_in_threadpool(
                create_conversation,
                user_id,
                request.message,
            )
            conversation_id = conversation["conversation_id"]

        await run_in_threadpool(
            save_chat,
            user_id,
            request.message,
            answer,
            sources,
            selected_ids,
        )
        await run_in_threadpool(
            save_conversation_message,
            user_id,
            conversation_id,
            "user",
            request.message,
            sources,
            selected_ids,
        )
        await run_in_threadpool(
            save_conversation_message,
            user_id,
            conversation_id,
            "assistant",
            answer,
            sources,
            selected_ids,
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "The answer was generated, but chat history could not be saved.",
            ),
        ) from error
    return timestamp, conversation_id


async def _load_conversation_context(
    user_id: str,
    conversation_id: str | None,
) -> list[dict[str, str]]:
    if not conversation_id:
        return []
    try:
        records = await run_in_threadpool(
            list_recent_conversation_messages,
            user_id,
            conversation_id,
            20,
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "The conversation context is temporarily unavailable.",
            ),
        ) from error
    history: list[dict[str, str]] = []
    remaining_chars = MAX_CONVERSATION_CONTEXT_CHARS
    for record in reversed(records):
        role = record.get("role")
        content = record.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        if remaining_chars <= 0:
            break
        content = content[-remaining_chars:]
        history.append({"role": role, "content": content})
        remaining_chars -= len(content)
    history.reverse()
    return history


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> ChatResponse:
    history = await _load_conversation_context(
        user["user_id"],
        request.conversation_id,
    )
    context, sources, selected_ids = await _prepare_chat(
        request,
        user["user_id"],
    )

    if selected_ids and context is None:
        answer = "I couldn't find that information in the selected files."
    else:
        try:
            answer = await generate_answer(request.message, context, history)
        except ChatbotConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ChatbotResponseError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    timestamp, conversation_id = await _save_chat_history(
        request,
        user["user_id"],
        answer,
        sources,
        selected_ids,
    )
    return ChatResponse(
        response=answer,
        sources=sources,
        timestamp=timestamp,
        conversation_id=conversation_id,
    )


@app.post("/api/chat/stream")
async def stream_chat(
    request: ChatRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> StreamingResponse:
    history = await _load_conversation_context(
        user["user_id"],
        request.conversation_id,
    )
    context, sources, selected_ids = await _prepare_chat(
        request,
        user["user_id"],
    )

    async def events():
        answer_parts: list[str] = []
        if selected_ids and context is None:
            answer_parts.append("I couldn't find that information in the selected files.")
            yield _sse_event({"type": "delta", "content": answer_parts[-1]})
        else:
            try:
                async for fragment in stream_answer(
                    request.message,
                    context,
                    history,
                ):
                    answer_parts.append(fragment)
                    yield _sse_event({"type": "delta", "content": fragment})
            except ChatbotConfigurationError as error:
                yield _sse_event({"type": "error", "message": str(error)})
                return
            except ChatbotResponseError as error:
                yield _sse_event({"type": "error", "message": str(error)})
                return

        answer = "".join(answer_parts)
        try:
            timestamp, conversation_id = await _save_chat_history(
                request,
                user["user_id"],
                answer,
                sources,
                selected_ids,
            )
        except HTTPException as error:
            yield _sse_event({"type": "error", "message": error.detail})
            return

        yield _sse_event(
            {
                "type": "done",
                "timestamp": timestamp,
                "sources": sources,
                "conversation_id": conversation_id,
            }
        )

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post(
    "/api/documents",
    response_model=DocumentRecord,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(get_current_user),
) -> DocumentRecord:
    try:
        await run_in_threadpool(check_database_connection)
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "MongoDB is unavailable. Check the Atlas connection and network access.",
            ),
        ) from error

    document_id, filename, content_type, content = await _read_upload_file(file)
    try:
        return await _process_upload_content(
            document_id,
            filename,
            content_type,
            content,
            None,
            user["user_id"],
        )
    except (PdfTooLargeError, DocumentTooLargeError) as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (PdfProcessingError, DocumentProcessingError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except EmbeddingError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except VectorStoreError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


async def _read_upload_file(
    file: UploadFile,
) -> tuple[str, str | None, str | None, bytes]:
    upload_started = time.perf_counter()
    content = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    await file.close()
    logger.info(
        "Upload stage=file_read bytes=%d duration_ms=%.1f",
        len(content),
        (time.perf_counter() - upload_started) * 1000,
    )
    return uuid.uuid4().hex, file.filename, file.content_type, content


async def _run_document_processor(
    document_id: str,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    progress_callback: Callable[[str], None] | None,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _document_processing_executor,
        process_document,
        document_id,
        filename,
        content_type,
        content,
        progress_callback,
    )


def _finish_background_document_task(task: asyncio.Task[Any]) -> None:
    _background_document_tasks.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.error(
            "Background document processing failed with %s.",
            type(error).__name__,
        )


async def _process_upload_content(
    document_id: str,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    progress_callback: Callable[[str], None] | None = None,
    user_id: str = "",
) -> DocumentRecord:
    content_sha256 = hashlib.sha256(content).hexdigest()
    lock_key = (user_id, content_sha256)
    lock = _document_upload_locks.setdefault(lock_key, asyncio.Lock())
    _document_upload_lock_users[lock_key] = _document_upload_lock_users.get(lock_key, 0) + 1
    acquired = False
    try:
        await lock.acquire()
        acquired = True
        database_lookup_started = time.perf_counter()
        try:
            existing_documents = await run_in_threadpool(
                list_document_metadata,
                user_id,
            )
        except (DatabaseConfigurationError, PyMongoError) as error:
            raise HTTPException(
                status_code=503,
                detail="Saved documents could not be checked before processing.",
            ) from error
        finally:
            logger.info(
                "Upload stage=database_lookup document_id=%s duration_ms=%.1f",
                document_id,
                (time.perf_counter() - database_lookup_started) * 1000,
            )
        existing = next(
            (
                document
                for document in existing_documents
                if document.get("content_sha256") == content_sha256
                and document.get("status") == "ready"
            ),
            None,
        )
        if existing is not None:
            if progress_callback is not None:
                progress_callback("Ready")
            return DocumentRecord(**existing)

        record = await _run_document_processor(
            document_id,
            filename,
            content_type,
            content,
            progress_callback,
        )

        database_storage_started = time.perf_counter()
        try:
            await run_in_threadpool(save_document_metadata, user_id, record)
        except (DatabaseConfigurationError, PyMongoError) as error:
            try:
                await run_in_threadpool(remove_document_files, document_id)
            except OSError as cleanup_error:
                logger.error(
                    "Could not clean up local document files after a metadata save failure: %s",
                    cleanup_error,
                )
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Document metadata could not be saved and local temporary files "
                        "could not be removed."
                    ),
                ) from cleanup_error
            raise HTTPException(
                status_code=503,
                detail="The file was processed, but its metadata could not be saved.",
            ) from error
        finally:
            logger.info(
                "Upload stage=database_storage document_id=%s duration_ms=%.1f",
                document_id,
                (time.perf_counter() - database_storage_started) * 1000,
            )

        if progress_callback is not None:
            progress_callback("Ready")
        return DocumentRecord(**record)
    finally:
        if acquired:
            lock.release()
        remaining_users = _document_upload_lock_users[lock_key] - 1
        if remaining_users == 0:
            _document_upload_lock_users.pop(lock_key)
            _document_upload_locks.pop(lock_key)
        else:
            _document_upload_lock_users[lock_key] = remaining_users


@app.post("/api/documents/stream")
async def upload_document_stream(
    file: UploadFile = File(...),
    user: dict[str, Any] = Depends(get_current_user),
) -> StreamingResponse:
    try:
        await run_in_threadpool(check_database_connection)
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "MongoDB is unavailable. Check the Atlas connection and network access.",
            ),
        ) from error

    document_id, filename, content_type, content = await _read_upload_file(file)

    async def events():
        event_loop = asyncio.get_running_loop()
        stage_queue: asyncio.Queue[str] = asyncio.Queue()

        def report_stage(message: str) -> None:
            event_loop.call_soon_threadsafe(stage_queue.put_nowait, message)

        task = asyncio.create_task(
            _process_upload_content(
                document_id,
                filename,
                content_type,
                content,
                report_stage,
                user["user_id"],
            )
        )
        _background_document_tasks.add(task)
        task.add_done_callback(_finish_background_document_task)
        while not task.done():
            try:
                stage = await asyncio.wait_for(stage_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            yield _sse_event({"type": "stage", "message": stage})

        while not stage_queue.empty():
            yield _sse_event({"type": "stage", "message": stage_queue.get_nowait()})

        try:
            record = await task
        except (PdfTooLargeError, DocumentTooLargeError) as error:
            yield _sse_event({"type": "error", "message": str(error)})
            return
        except (PdfProcessingError, DocumentProcessingError) as error:
            yield _sse_event({"type": "error", "message": str(error)})
            return
        except EmbeddingError as error:
            yield _sse_event({"type": "error", "message": str(error)})
            return
        except VectorStoreError as error:
            yield _sse_event({"type": "error", "message": str(error)})
            return
        except HTTPException as error:
            yield _sse_event({"type": "error", "message": str(error.detail)})
            return

        yield _sse_event({"type": "done", "document": record.model_dump()})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/documents", response_model=DocumentListResponse)
async def documents(
    user: dict[str, Any] = Depends(get_current_user),
) -> DocumentListResponse:
    try:
        records = await run_in_threadpool(
            list_document_metadata,
            user["user_id"],
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "The document list is unavailable. Check the MongoDB connection.",
            ),
        ) from error
    return DocumentListResponse(documents=records)


@app.delete("/api/documents/{document_id}")
async def delete_document(
    document_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise HTTPException(status_code=400, detail="The document identifier is invalid.")

    try:
        record = await run_in_threadpool(
            get_document_metadata,
            user["user_id"],
            document_id,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        await run_in_threadpool(
            set_document_status,
            user["user_id"],
            document_id,
            "deleting",
        )
        await run_in_threadpool(remove_document_files, document_id)
        await run_in_threadpool(
            delete_document_metadata,
            user["user_id"],
            document_id,
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "The document could not be removed from MongoDB.",
            ),
        ) from error
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="The local document or search index could not be deleted.",
        ) from error

    return {"message": "Document deleted."}


@app.get("/api/history", response_model=HistoryResponse)
async def history(
    user: dict[str, Any] = Depends(get_current_user),
) -> HistoryResponse:
    try:
        records = await run_in_threadpool(
            get_chat_history,
            user["user_id"],
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "Chat history is temporarily unavailable. Check the MongoDB connection.",
            ),
        ) from error
    return HistoryResponse(history=records)


@app.delete("/api/history", response_model=ClearHistoryResponse)
async def delete_history(
    user: dict[str, Any] = Depends(get_current_user),
) -> ClearHistoryResponse:
    try:
        deleted_count = await run_in_threadpool(
            clear_chat_history,
            user["user_id"],
        )
    except DatabaseConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail=_database_error_detail(
                error,
                "Chat history could not be cleared. Check the MongoDB connection.",
            ),
        ) from error

    return ClearHistoryResponse(
        message="Chat history cleared.", deleted_count=deleted_count
    )


app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="frontend")
