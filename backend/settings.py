import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
load_dotenv(BACKEND_DIR / ".env")

SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip()
if not SESSION_SECRET:
    SESSION_SECRET = os.getenv("SECRET_KEY", "").strip()
if not SESSION_SECRET:
    SESSION_SECRET = "local-development-secret-change-before-deploy"

COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "paperwise_session").strip()
CSRF_COOKIE_NAME = os.getenv("CSRF_COOKIE_NAME", "paperwise_csrf").strip()
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

EMAIL_PROVIDER = os.getenv("EMAIL_PROVIDER", "smtp").strip().lower()
EMAIL_HOST = os.getenv("EMAIL_HOST", "").strip()
try:
    EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587").strip())
except ValueError as error:
    raise ValueError("EMAIL_PORT must be a valid integer.") from error
EMAIL_USERNAME = os.getenv("EMAIL_USERNAME", "").strip()
EMAIL_PASSWORD = "".join(os.getenv("EMAIL_PASSWORD", "").split())
EMAIL_FROM = os.getenv("EMAIL_FROM", "").strip()
FRONTEND_URL = os.getenv(
    "FRONTEND_URL",
    "http://127.0.0.1:8000",
).strip().rstrip("/")

if os.getenv("APP_DATA_DIR"):
    APP_DATA_DIR = Path(os.environ["APP_DATA_DIR"]).expanduser()
elif os.name == "nt":
    APP_DATA_DIR = Path(
        os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local")
    ) / "CollegeAssistantChatbot"
else:
    APP_DATA_DIR = Path(
        os.getenv("XDG_DATA_HOME", Path.home() / ".local" / "share")
    ) / "college-assistant-chatbot"

DOCUMENT_STORAGE_DIR = APP_DATA_DIR / "documents"
INDEX_STORAGE_DIR = APP_DATA_DIR / "indexes"

try:
    MAX_PDF_SIZE_MB = int(os.getenv("MAX_PDF_SIZE_MB", "20"))
    MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200"))
    MAX_PDF_PROCESSING_SECONDS = int(
        os.getenv("MAX_PDF_PROCESSING_SECONDS", "240")
    )
    MAX_RETRIEVAL_CHUNKS = int(os.getenv("MAX_RETRIEVAL_CHUNKS", "5"))
    MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.25"))
    MAX_VISION_IMAGES_PER_DOCUMENT = int(
        os.getenv("MAX_VISION_IMAGES_PER_DOCUMENT", "8")
    )
    MAX_VISION_IMAGE_BYTES = int(
        os.getenv("MAX_VISION_IMAGE_KB", "2048")
    ) * 1024
except ValueError as error:
    raise ValueError("PDF, retrieval, and vision settings must be valid numbers.") from error

if MAX_PDF_SIZE_MB < 1:
    raise ValueError("MAX_PDF_SIZE_MB must be at least 1.")
if MAX_PDF_PAGES < 1:
    raise ValueError("MAX_PDF_PAGES must be at least 1.")
if not 30 <= MAX_PDF_PROCESSING_SECONDS <= 240:
    raise ValueError("MAX_PDF_PROCESSING_SECONDS must be between 30 and 240.")
if MAX_RETRIEVAL_CHUNKS < 1:
    raise ValueError("MAX_RETRIEVAL_CHUNKS must be at least 1.")
if MAX_VISION_IMAGES_PER_DOCUMENT < 0:
    raise ValueError("MAX_VISION_IMAGES_PER_DOCUMENT cannot be negative.")
if MAX_VISION_IMAGE_BYTES < 1024:
    raise ValueError("MAX_VISION_IMAGE_KB must be at least 1.")
if MAX_VISION_IMAGE_BYTES > 20 * 1024 * 1024:
    raise ValueError("MAX_VISION_IMAGE_KB cannot exceed Groq's 20 MB image limit.")

GROQ_VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL", "qwen/qwen3.8-27b"
).strip()
if not GROQ_VISION_MODEL:
    raise ValueError("GROQ_VISION_MODEL cannot be empty.")

MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
MAX_UPLOAD_SIZE_BYTES = MAX_PDF_SIZE_BYTES
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
if not EMBEDDING_MODEL:
    raise ValueError("EMBEDDING_MODEL cannot be empty.")
