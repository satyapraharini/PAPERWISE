import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from fastapi.testclient import TestClient
from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
import database
from auth import get_current_user
from settings import FRONTEND_URL


class AuthEmailRouteTests(unittest.TestCase):
    def setUp(self):
        self.startup_patches = (
            patch("main.check_database_connection"),
            patch("main.ensure_indexes"),
        )
        for mocked in self.startup_patches:
            mocked.start()

    def tearDown(self):
        for mocked in reversed(self.startup_patches):
            mocked.stop()
        main.app.dependency_overrides.clear()

    def test_registration_creates_account_without_sending_email(self):
        created_user = {
            "user_id": "new-user",
            "name": "Route Test",
            "email": "route-test@gmail.com",
            "password_hash": "argon2$test-hash",
        }
        with (
            patch("main.create_user", return_value=created_user) as create_user,
            patch("main.hash_password", return_value="argon2$test-hash"),
            patch("main.get_user_by_email", return_value=created_user),
            patch("main.verify_password", return_value=True),
            patch(
                "main.create_session_token",
                return_value=("new-session", datetime.now(timezone.utc) + timedelta(hours=1)),
            ),
            patch("main.send_email") as send_email,
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/auth/register",
                json={
                    "name": "Route Test",
                    "email": "route-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                    "confirm_password": "Strong-Test-Password-123!",
                },
            )
            login_response = client.post(
                "/api/auth/login",
                json={
                    "email": "route-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                },
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(login_response.status_code, 200)
        self.assertIn("sign in", response.json()["message"].lower())
        create_user.assert_called_once()
        self.assertNotEqual(
            create_user.call_args.args[2],
            "Strong-Test-Password-123!",
        )
        send_email.assert_not_called()

    def test_registration_login_and_logout_manage_a_persistent_session(self):
        class MemoryCollection:
            def __init__(self):
                self.records = []

            def insert_one(self, record):
                self.records.append(dict(record))

            def find_one(self, query, projection=None):
                _ = projection
                return next(
                    (
                        dict(record)
                        for record in self.records
                        if all(record.get(key) == value for key, value in query.items())
                    ),
                    None,
                )

            def delete_one(self, query):
                initial_count = len(self.records)
                self.records = [
                    record
                    for record in self.records
                    if not all(record.get(key) == value for key, value in query.items())
                ]
                return type(
                    "DeleteResult",
                    (),
                    {"deleted_count": initial_count - len(self.records)},
                )()

        users = MemoryCollection()
        sessions = MemoryCollection()
        collections = {"users": users, "sessions": sessions}
        with (
            patch(
                "database._get_collection",
                side_effect=lambda name: collections[name],
            ),
            TestClient(main.app) as client,
        ):
            registration_response = client.post(
                "/api/auth/register",
                json={
                    "name": "Session Test",
                    "email": "session-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                    "confirm_password": "Strong-Test-Password-123!",
                },
            )
            login_response = client.post(
                "/api/auth/login",
                json={
                    "email": "session-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                },
            )
            current_user_response = client.get("/api/auth/me")
            logout_response = client.post(
                "/api/auth/logout",
                headers={
                    "X-CSRF-Token": client.cookies.get(main.CSRF_COOKIE_NAME),
                },
            )
            signed_out_response = client.get("/api/auth/me")

        self.assertEqual(registration_response.status_code, 201)
        self.assertEqual(login_response.status_code, 200)
        self.assertEqual(current_user_response.status_code, 200)
        self.assertEqual(current_user_response.json()["email"], "session-test@gmail.com")
        self.assertEqual(logout_response.status_code, 200)
        self.assertEqual(signed_out_response.status_code, 401)
        self.assertEqual(sessions.records, [])

    def test_unverified_legacy_account_can_log_in_and_logout(self):
        test_user = {
            "user_id": "unverified-user",
            "name": "Legacy User",
            "email": "legacy@gmail.com",
            "password_hash": "argon2$test-hash",
            "email_verified": False,
        }
        main.app.dependency_overrides[get_current_user] = lambda: test_user
        expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        with (
            patch("main.get_user_by_email", return_value=test_user),
            patch("main.verify_password", return_value=True),
            patch("main.create_session_token", return_value=("session-token", expires_at)),
            patch("main.invalidate_session") as invalidate_session,
            TestClient(main.app) as client,
        ):
            login_response = client.post(
                "/api/auth/login",
                json={
                    "email": test_user["email"],
                    "password": "Strong-Test-Password-123!",
                },
            )

            self.assertEqual(login_response.status_code, 200)
            self.assertTrue(login_response.cookies.get(main.COOKIE_NAME))
            self.assertTrue(login_response.cookies.get(main.CSRF_COOKIE_NAME))

            csrf_token = login_response.cookies.get(main.CSRF_COOKIE_NAME)
            logout_response = client.post(
                "/api/auth/logout",
                headers={"X-CSRF-Token": csrf_token},
            )
            self.assertEqual(logout_response.status_code, 200)
            invalidate_session.assert_called_once_with("session-token")

            relogin_response = client.post(
                "/api/auth/login",
                json={
                    "email": test_user["email"],
                    "password": "Strong-Test-Password-123!",
                },
            )

        self.assertEqual(relogin_response.status_code, 200)

    def test_login_session_survives_mongo_naive_expiry_on_chatbot_auth_check(self):
        test_user = {
            "user_id": "session-user",
            "name": "Session User",
            "email": "session-user@gmail.com",
            "password_hash": "argon2$test-hash",
        }

        class MongoLikeCollection:
            def __init__(self, records=()):
                self.records = [dict(record) for record in records]

            def insert_one(self, record):
                stored = dict(record)
                expiry = stored.get("expires_at")
                if isinstance(expiry, datetime) and expiry.tzinfo is not None:
                    stored["expires_at"] = expiry.astimezone(timezone.utc).replace(
                        tzinfo=None
                    )
                self.records.append(stored)

            def find_one(self, query, projection=None):
                return next(
                    (
                        dict(record)
                        for record in self.records
                        if all(record.get(key) == value for key, value in query.items())
                    ),
                    None,
                )

        sessions = MongoLikeCollection()
        users = MongoLikeCollection([test_user])
        collections = {"sessions": sessions, "users": users}
        with (
            patch("main.get_user_by_email", return_value=test_user),
            patch("main.verify_password", return_value=True),
            patch(
                "database._get_collection",
                side_effect=lambda name: collections[name],
            ),
            TestClient(main.app) as client,
        ):
            login_response = client.post(
                "/api/auth/login",
                json={
                    "email": test_user["email"],
                    "password": "Strong-Test-Password-123!",
                },
            )
            chatbot_auth_response = client.get("/api/auth/me")

        self.assertEqual(login_response.status_code, 200)
        self.assertEqual(chatbot_auth_response.status_code, 200)
        self.assertEqual(chatbot_auth_response.json()["user_id"], test_user["user_id"])

    def test_expired_mongo_naive_session_is_still_deleted(self):
        expired_session = {
            "session_id": "expired-session",
            "user_id": "expired-user",
            "expires_at": (
                datetime.now(timezone.utc) - timedelta(minutes=1)
            ).replace(tzinfo=None),
        }

        class Sessions:
            def __init__(self):
                self.deleted = []

            def find_one(self, query, projection=None):
                return expired_session

            def delete_one(self, query):
                self.deleted.append(query)
                return type("DeleteResult", (), {"deleted_count": 1})()

        sessions = Sessions()
        with patch("database._get_collection", return_value=sessions):
            result = database.get_session("expired-session")

        self.assertIsNone(result)
        self.assertEqual(sessions.deleted, [{"session_id": "expired-session"}])

    def test_incorrect_login_credentials_return_clear_401(self):
        test_user = {
            "user_id": "wrong-password-user",
            "email": "wrong-password@gmail.com",
            "password_hash": "argon2$test-hash",
        }
        with (
            patch("main.get_user_by_email", return_value=test_user),
            patch("main.verify_password", return_value=False),
            patch("main.create_session_token") as create_session,
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/auth/login",
                json={
                    "email": test_user["email"],
                    "password": "Wrong-Password-123!",
                },
            )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Email or password is incorrect.")
        create_session.assert_not_called()

    def test_registration_and_login_explain_mongodb_atlas_authentication_failure(self):
        registration_error = OperationFailure("authentication failed", code=8000)
        with (
            patch("main.hash_password", return_value="argon2$test-hash"),
            patch("main.create_user", side_effect=registration_error),
            patch(
                "main.get_user_by_email",
                side_effect=OperationFailure("authentication failed", code=8000),
            ),
            TestClient(main.app) as client,
        ):
            registration_response = client.post(
                "/api/auth/register",
                json={
                    "name": "Route Test",
                    "email": "route-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                    "confirm_password": "Strong-Test-Password-123!",
                },
            )
            login_response = client.post(
                "/api/auth/login",
                json={
                    "email": "route-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                },
            )

        for response in (registration_response, login_response):
            self.assertEqual(response.status_code, 503)
            self.assertIn("MongoDB Atlas rejected authentication", response.json()["detail"])

    def test_registration_reports_mongodb_tls_handshake_failure(self):
        with (
            patch("main.hash_password", return_value="argon2$test-hash"),
            patch(
                "main.create_user",
                side_effect=ServerSelectionTimeoutError("SSL handshake failed"),
            ),
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/auth/register",
                json={
                    "name": "Route Test",
                    "email": "route-test@gmail.com",
                    "password": "Strong-Test-Password-123!",
                    "confirm_password": "Strong-Test-Password-123!",
                },
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("MongoDB TLS negotiation failed", response.json()["detail"])

    def test_session_cookie_expiration_is_serialized_as_http_date(self):
        test_user = {
            "user_id": "cookie-user",
            "name": "Cookie User",
            "email": "cookie-user@gmail.com",
            "password_hash": "argon2$test-hash",
        }
        with (
            patch("main.get_user_by_email", return_value=test_user),
            patch("main.verify_password", return_value=True),
            patch(
                "main.create_session_token",
                return_value=("session-token", datetime.now(timezone.utc) + timedelta(days=7)),
            ),
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/auth/login",
                json={
                    "email": test_user["email"],
                    "password": "Strong-Test-Password-123!",
                },
            )

        self.assertEqual(response.status_code, 200)
        session_cookie = response.cookies.get(main.COOKIE_NAME)
        self.assertTrue(session_cookie)
        self.assertIn("expires=", response.headers["set-cookie"].lower())
        self.assertNotIn("+00:00", response.headers["set-cookie"])

    def test_chat_stream_requires_a_matching_csrf_cookie_and_header(self):
        csrf_token = "test-csrf-token"
        with TestClient(main.app) as client:
            missing_cookie_and_header = client.post(
                "/api/chat/stream",
                json={"message": "Test message"},
            )
            client.cookies.set(main.CSRF_COOKIE_NAME, csrf_token)
            missing_header = client.post(
                "/api/chat/stream",
                json={"message": "Test message"},
            )
            mismatched_header = client.post(
                "/api/chat/stream",
                json={"message": "Test message"},
                headers={"X-CSRF-Token": "different-token"},
            )
            matching_header = client.post(
                "/api/chat/stream",
                json={"message": "Test message"},
                headers={"X-CSRF-Token": csrf_token},
            )

        self.assertEqual(missing_cookie_and_header.status_code, 403)
        self.assertEqual(missing_header.status_code, 403)
        self.assertEqual(mismatched_header.status_code, 403)
        self.assertEqual(matching_header.status_code, 401)
        self.assertEqual(
            missing_header.json()["detail"],
            "CSRF validation failed.",
        )

    def test_forgot_password_sends_hashed_token_link_to_reset_page(self):
        test_user = {
            "user_id": "reset-user-id",
            "name": "Route Test",
            "email": "reset-test@example.com",
        }
        sent = {}
        saved = {}
        with (
            patch("main.allow_email_attempt", return_value=True),
            patch("main.validate_email_settings"),
            patch("main.get_user_by_email", return_value=test_user),
            patch(
                "main.save_password_reset_token",
                side_effect=lambda user_id, token_hash, expires_at: saved.update(
                    user_id=user_id,
                    token_hash=token_hash,
                    expires_at=expires_at,
                ),
            ),
            patch(
                "main.send_email",
                side_effect=lambda *args: sent.update(
                    recipient=args[0],
                    subject=args[1],
                    html=args[2],
                    text=args[3],
                ),
            ),
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/auth/forgot-password",
                json={"email": test_user["email"]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(sent["recipient"], test_user["email"])
        self.assertIn(f"{FRONTEND_URL}/reset-password.html?token=", sent["text"])
        self.assertRegex(saved["token_hash"], r"^[0-9a-f]{64}$")
        self.assertNotIn(saved["token_hash"], sent["text"])
        self.assertLessEqual(
            (saved["expires_at"] - datetime.now(timezone.utc)).total_seconds(),
            15 * 60,
        )

    def test_expired_or_reused_reset_tokens_are_rejected(self):
        with (
            patch("main.consume_password_reset_token", return_value=False) as consume,
            patch("main.hash_password", return_value="argon2$test-hash"),
            TestClient(main.app) as client,
        ):
            expired_response = client.post(
                "/api/auth/reset-password",
                json={
                    "token": "expired-token-" + "x" * 24,
                    "password": "Strong-New-Password-123!",
                    "confirm_password": "Strong-New-Password-123!",
                },
            )
            reused_response = client.post(
                "/api/auth/reset-password",
                json={
                    "token": "reused-token-" + "x" * 24,
                    "password": "Strong-New-Password-123!",
                    "confirm_password": "Strong-New-Password-123!",
                },
            )

        self.assertEqual(expired_response.status_code, 400)
        self.assertEqual(reused_response.status_code, 400)
        self.assertIn("expired", expired_response.json()["detail"])
        self.assertEqual(consume.call_count, 2)

    def test_password_reset_succeeds_and_returns_sign_in_message(self):
        with (
            patch("main.consume_password_reset_token", return_value=True) as consume,
            patch("main.hash_password", return_value="argon2$test-hash"),
            TestClient(main.app) as client,
        ):
            response = client.post(
                "/api/auth/reset-password",
                json={
                    "token": "valid-reset-token-" + "x" * 24,
                    "password": "Strong-New-Password-123!",
                    "confirm_password": "Strong-New-Password-123!",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("sign in again", response.json()["message"].lower())
        self.assertEqual(consume.call_args.args[1], "argon2$test-hash")

    def test_reset_token_database_consumer_enforces_expiry_and_single_use(self):
        now = datetime.now(timezone.utc)
        records = {
            "expired-hash": {
                "user_id": "expired-user",
                "token_hash": "expired-hash",
                "expires_at": now - timedelta(seconds=1),
                "used": False,
            },
            "valid-hash": {
                "user_id": "valid-user",
                "token_hash": "valid-hash",
                "expires_at": now + timedelta(minutes=5),
                "used": False,
            },
        }

        class FakeCollection:
            def __init__(self):
                self.updates = []

            def find_one_and_update(self, query, update, return_document):
                record = records.get(query["token_hash"])
                if (
                    record is None
                    or record["used"] != query["used"]
                    or record["expires_at"] <= query["expires_at"]["$gt"]
                ):
                    return None
                record.update(update["$set"])
                return dict(record)

            def update_one(self, query, update):
                self.updates.append((query, update))

        tokens = FakeCollection()
        users = FakeCollection()
        with (
            patch(
                "database._get_collection",
                side_effect=lambda name: tokens if name == "password_reset_tokens" else users,
            ),
            patch("database.delete_user_sessions") as delete_sessions,
        ):
            expired = database.consume_password_reset_token(
                "expired-hash",
                "argon2$new-hash",
            )
            first_use = database.consume_password_reset_token(
                "valid-hash",
                "argon2$new-hash",
            )
            second_use = database.consume_password_reset_token(
                "valid-hash",
                "argon2$new-hash",
            )

        self.assertFalse(expired)
        self.assertTrue(first_use)
        self.assertFalse(second_use)
        self.assertEqual(len(users.updates), 1)
        delete_sessions.assert_called_once_with("valid-user")

    def test_conversations_are_scoped_to_the_authenticated_user(self):
        first_user = {"user_id": "user-one"}
        second_user = {"user_id": "user-two"}
        owners = {"conversation-one": "user-one"}

        def find_conversation(user_id, conversation_id):
            if owners.get(conversation_id) != user_id:
                return None
            return {"conversation_id": conversation_id, "user_id": user_id}

        with (
            patch("main.get_conversation", side_effect=find_conversation),
            patch("main.list_conversation_messages", return_value=[]),
            TestClient(main.app) as client,
        ):
            main.app.dependency_overrides[get_current_user] = lambda: first_user
            first_response = client.get("/api/conversations/conversation-one")
            main.app.dependency_overrides[get_current_user] = lambda: second_user
            second_response = client.get("/api/conversations/conversation-one")

        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(second_response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
