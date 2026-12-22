import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Cookie, HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, TimestampSigner

from database import (
    create_session,
    delete_session,
    get_session,
    get_user_by_id,
)
from settings import (
    COOKIE_NAME,
    COOKIE_SECURE,
    SESSION_SECRET,
)

password_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
)
session_signer = TimestampSigner(SESSION_SECRET)


class AuthenticationError(Exception):
    pass


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return password_hasher.verify(password_hash, password)
    except VerifyMismatchError:
        return False


def validate_password(password: str) -> str | None:
    if len(password) < 12:
        return "Password must be at least 12 characters."
    if not any(character.isupper() for character in password):
        return "Password must include an uppercase letter."
    if not any(character.islower() for character in password):
        return "Password must include a lowercase letter."
    if not any(character.isdigit() for character in password):
        return "Password must include a number."
    if not any(character in "!@#$%^&*()-_=+[]{};:,./?" for character in password):
        return "Password must include a special character."
    return None


def create_session_token(user_id: str) -> tuple[str, datetime]:
    session_id = uuid.uuid4().hex
    expires_at = datetime.now(timezone.utc) + timedelta(days=7)
    create_session(session_id, user_id, expires_at)
    signed_token = session_signer.sign(session_id).decode("ascii")
    return signed_token, expires_at


def invalidate_session(token: str) -> None:
    try:
        session_id = session_signer.unsign(
            token.encode("ascii"),
            max_age=7 * 24 * 60 * 60,
        ).decode("ascii")
        delete_session(session_id)
    except (BadSignature, SignatureExpired, UnicodeDecodeError):
        return


def _get_session_user(token: str) -> dict[str, Any]:
    try:
        session_id = session_signer.unsign(
            token.encode("ascii"),
            max_age=7 * 24 * 60 * 60,
        ).decode("ascii")
    except (BadSignature, SignatureExpired, UnicodeDecodeError) as error:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please sign in.") from error

    session = get_session(session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please sign in.")

    user = get_user_by_id(session["user_id"])
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please sign in.")
    return user


async def get_current_user(
    request: Request,
    session_token: str | None = Cookie(default=None, alias=COOKIE_NAME),
) -> dict[str, Any]:
    token = session_token or request.headers.get("X-Session-Token")
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Please sign in.")
    return _get_session_user(token)


def generate_secure_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
