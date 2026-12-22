import csv
import io
import re
import warnings
import zipfile
from pathlib import PurePosixPath
from typing import Any

from PIL import Image, ImageOps
from pytesseract import TesseractError, TesseractNotFoundError

from pdf_processing import (
    _configure_tesseract,
    _ocr_image,
    clean_text,
)
from settings import MAX_PDF_SIZE_BYTES

MAX_IMAGE_PIXELS = 40_000_000
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_DOCX_MEMBERS = 10_000
MAX_CHUNK_CHARS = 1000
CHUNK_OVERLAP_CHARS = 150

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SUPPORTED_EXTENSIONS = {
    ".csv": "csv",
    ".docx": "docx",
    ".md": "markdown",
    ".txt": "text",
    **{extension: "image" for extension in IMAGE_EXTENSIONS},
}


class DocumentProcessingError(Exception):
    """Raised when an uploaded non-PDF file cannot be safely extracted."""


class DocumentTooLargeError(DocumentProcessingError):
    """Raised when an uploaded non-PDF file exceeds the configured size limit."""


def validate_document_upload(
    filename: str | None,
    content_type: str | None,
    content: bytes,
) -> tuple[str, str, str]:
    if len(content) > MAX_PDF_SIZE_BYTES:
        raise DocumentTooLargeError(
            f"Files must be {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB or smaller."
        )
    if not filename:
        raise DocumentProcessingError("Choose a supported file to upload.")

    normalized_name = filename.replace("\\", "/")
    display_name = PurePosixPath(normalized_name).name
    extension = PurePosixPath(display_name).suffix.lower()
    file_type = SUPPORTED_EXTENSIONS.get(extension)
    if file_type is None:
        raise DocumentProcessingError(
            "Supported files are PDF, TXT, Markdown, CSV, DOCX, and common images."
        )

    display_name = re.sub(r"[^\w .()\-]", "_", display_name, flags=re.UNICODE).strip()
    if not display_name or display_name in {".", ".."}:
        raise DocumentProcessingError("The filename is not valid.")

    if file_type == "image" and content_type and not (
        content_type.startswith("image/") or content_type == "application/octet-stream"
    ):
        raise DocumentProcessingError("The uploaded file must contain an image.")
    if file_type == "docx" and content_type and content_type not in {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    }:
        raise DocumentProcessingError("The uploaded file must be a DOCX document.")
    if file_type in {"text", "markdown", "csv"} and content_type and not (
        content_type.startswith("text/")
        or content_type in {
            "application/csv",
            "application/vnd.ms-excel",
            "application/octet-stream",
        }
    ):
        raise DocumentProcessingError("The uploaded file must contain readable text.")

    return display_name, file_type, extension[1:]


def _decode_text(content: bytes) -> str:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentProcessingError(
            "Text, Markdown, and CSV files must use UTF-8 encoding."
        ) from error
    if "\x00" in text:
        raise DocumentProcessingError("The uploaded text file contains binary data.")
    return text


def _csv_text(content: bytes) -> str:
    text = _decode_text(content)
    try:
        rows = csv.reader(io.StringIO(text, newline=""), strict=True)
        rendered_rows = [" | ".join(cell.strip() for cell in row) for row in rows]
    except csv.Error as error:
        raise DocumentProcessingError("The CSV file could not be parsed.") from error
    return "\n".join(rendered_rows)


def _docx_text(content: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if (
                len(members) > MAX_DOCX_MEMBERS
                or sum(member.file_size for member in members)
                > MAX_DOCX_UNCOMPRESSED_BYTES
                or "word/document.xml" not in archive.namelist()
            ):
                raise DocumentProcessingError(
                    "The DOCX file is invalid or expands beyond the supported size."
                )
    except (OSError, zipfile.BadZipFile) as error:
        raise DocumentProcessingError("The DOCX file is invalid.") from error

    try:
        from docx import Document
        from docx.opc.exceptions import PackageNotFoundError
        from docx.oxml.exceptions import InvalidXmlError
        from lxml.etree import XMLSyntaxError
    except ImportError as error:
        raise DocumentProcessingError(
            "DOCX support requires python-docx. Install the project requirements."
        ) from error
    try:
        document = Document(io.BytesIO(content))
    except (
        InvalidXmlError,
        KeyError,
        OSError,
        PackageNotFoundError,
        ValueError,
        XMLSyntaxError,
        zipfile.BadZipFile,
    ) as error:
        raise DocumentProcessingError("The DOCX document could not be read.") from error

    sections = [paragraph.text.strip() for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            sections.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(section for section in sections if section)


def _image_text(content: bytes) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(content))
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise DocumentProcessingError(
                    "The image resolution exceeds the supported limit."
                )
            image.seek(0)
            image.load()
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((2400, 2400))
    except DocumentProcessingError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
    ) as error:
        raise DocumentProcessingError("The uploaded image is invalid or too large.") from error

    if not _configure_tesseract():
        raise DocumentProcessingError(
            "Image text extraction requires Tesseract OCR. Install Tesseract or set TESSERACT_CMD."
        )
    try:
        return _ocr_image(image)
    except (
        OSError,
        RuntimeError,
        TesseractError,
        TesseractNotFoundError,
        ValueError,
    ) as error:
        raise DocumentProcessingError(
            "Tesseract could not extract text from the image."
        ) from error


def extract_document_text(file_type: str, content: bytes) -> tuple[str, str]:
    if file_type == "text":
        return _decode_text(content), "text"
    if file_type == "markdown":
        return _decode_text(content), "text"
    if file_type == "csv":
        return _csv_text(content), "table"
    if file_type == "docx":
        return _docx_text(content), "text"
    if file_type == "image":
        return _image_text(content), "ocr"
    raise DocumentProcessingError("The uploaded file type is not supported.")


def chunk_document_text(
    document_id: str,
    filename: str,
    text: str,
    content_type: str,
    file_type: str,
) -> list[dict[str, Any]]:
    source_lines = [line.rstrip() for line in text.splitlines()]
    if not any(line.strip() for line in source_lines):
        raise DocumentProcessingError("No readable text was extracted from the file.")

    rendered = "\n".join(source_lines)
    chunks: list[dict[str, Any]] = []
    start = 0
    chunk_number = 0
    while start < len(rendered):
        end = min(start + MAX_CHUNK_CHARS, len(rendered))
        if end < len(rendered):
            boundary = rendered.rfind("\n", start + (MAX_CHUNK_CHARS * 3 // 4), end)
            if boundary > start:
                end = boundary

        chunk_text = rendered[start:end].strip()
        if chunk_text:
            first_line = rendered.count("\n", 0, start) + 1
            last_line = rendered.count("\n", 0, max(start, end - 1)) + 1
            if file_type == "csv":
                location = f"rows {first_line}-{last_line}"
            elif file_type == "docx":
                location = f"sections {first_line}-{last_line}"
            elif file_type == "image":
                location = "image OCR"
            else:
                location = f"lines {first_line}-{last_line}"
            chunks.append(
                {
                    "chunk_id": f"{document_id}:u{chunk_number}",
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": 1,
                    "location": location,
                    "content_type": content_type,
                    "metadata": {"file_type": file_type},
                    "text": chunk_text,
                }
            )
            chunk_number += 1

        if end >= len(rendered):
            break
        start = max(start + 1, end - CHUNK_OVERLAP_CHARS)

    if not chunks:
        raise DocumentProcessingError("No searchable text was extracted from the file.")
    return chunks
