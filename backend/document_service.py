import hashlib
import logging
import time
from datetime import datetime, timezone
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

from embeddings import EmbeddingError
from file_processing import (
    chunk_document_text,
    extract_document_text,
    validate_document_upload,
)
from pdf_processing import (
    PdfProcessingError,
    chunk_pdf_pages,
    check_pdf_processing_deadline,
    extract_pdf_pages,
    extract_visual_candidates,
    validate_pdf_upload,
)
from settings import (
    EMBEDDING_MODEL,
    MAX_PDF_PROCESSING_SECONDS,
    MAX_VISION_IMAGES_PER_DOCUMENT,
)
from vector_store import (
    VectorStoreError,
    build_index,
    delete_document_files,
    save_document,
    save_pdf,
)
from vision_service import VisionAnalysisError, describe_visual

logger = logging.getLogger(__name__)


def _log_stage_duration(
    stage: str,
    document_id: str,
    started_at: float,
    **details: Any,
) -> None:
    logger.info(
        "PDF stage=%s document_id=%s duration_ms=%.1f details=%s",
        stage,
        document_id,
        (time.perf_counter() - started_at) * 1000,
        details,
    )


def process_pdf_document(
    document_id: str,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + MAX_PDF_PROCESSING_SECONDS
    display_filename = validate_pdf_upload(filename, content_type, content)
    content_sha256 = hashlib.sha256(content).hexdigest()
    pages = extract_pdf_pages(content, progress_callback, deadline)

    warnings = [
        warning
        for page in pages
        for warning in page.get("warnings", [])
    ]
    vision_analyzed_count = 0
    image_analysis_started = time.perf_counter()
    try:
        if MAX_VISION_IMAGES_PER_DOCUMENT == 0:
            warnings.append(
                "Image analysis is disabled by configuration; image descriptions were not generated."
            )
            candidates = []
        else:
            if progress_callback is not None:
                progress_callback("Analyzing images...")
            candidates = extract_visual_candidates(
                content,
                pages,
                progress_callback,
                deadline,
            )
        if candidates and len(pages) > 12:
            warnings.append(
                "Visual analysis sampled a limited set of pages; not every image or diagram was analyzed."
            )
        for candidate_index, candidate in enumerate(candidates, start=1):
            check_pdf_processing_deadline(deadline)
            page_number = candidate["page_number"]
            if progress_callback is not None:
                progress_callback(
                    f"Analyzing image {candidate_index} of {len(candidates)} "
                    f"(page {page_number})..."
                )
            request_started = time.perf_counter()
            try:
                description = describe_visual(candidate)
            except VisionAnalysisError:
                warnings.append(
                    f"Image analysis was unavailable for page {page_number}; "
                    "OCR and selectable text remain searchable."
                )
                break
            finally:
                _log_stage_duration(
                    "image_analysis_request",
                    document_id,
                    request_started,
                    page=page_number,
                    image=candidate_index,
                )
            check_pdf_processing_deadline(deadline)
            page = pages[page_number - 1]
            page["blocks"].append(
                {
                    "text": description["description"],
                    "content_type": description["kind"],
                    "metadata": {
                        "bbox": candidate["bbox"],
                        "source_type": candidate["source_type"],
                        "embedded_size": candidate["embedded_size"],
                        "vision_model": description["model"],
                    },
                }
            )
            page["text"] = "\n".join(block["text"] for block in page["blocks"])
            vision_analyzed_count += 1
    finally:
        _log_stage_duration(
            "image_analysis",
            document_id,
            image_analysis_started,
            candidates=vision_analyzed_count,
        )

    if not any(page["text"].strip() for page in pages):
        failed_pages = [
            str(page["page_number"])
            for page in pages
            if page.get("warnings") or not page["text"].strip()
        ]
        page_detail = f" Pages not processed: {', '.join(map(str, failed_pages))}."
        raise PdfProcessingError(
            "No readable text or image description was extracted. Check Tesseract "
            "OCR and Groq vision configuration." + page_detail
        )

    if progress_callback is not None:
        progress_callback("Preparing document context...")
    context_started = time.perf_counter()
    try:
        chunks = chunk_pdf_pages(
            document_id,
            pages,
            display_filename,
            progress_callback=progress_callback,
            deadline=deadline,
        )
    finally:
        _log_stage_duration("document_context", document_id, context_started)
    check_pdf_processing_deadline(deadline)
    if progress_callback is not None:
        progress_callback("Creating searchable document index...")

    try:
        check_pdf_processing_deadline(deadline)
        file_storage_started = time.perf_counter()
        save_pdf(document_id, content)
        _log_stage_duration("document_file_storage", document_id, file_storage_started)
        build_index(document_id, chunks, EMBEDDING_MODEL)
        check_pdf_processing_deadline(deadline)
    except (
        EmbeddingError,
        PdfProcessingError,
        VectorStoreError,
        OSError,
        RuntimeError,
        ValueError,
    ):
        delete_document_files(document_id)
        raise

    return {
        "document_id": document_id,
        "filename": display_filename,
        "file_type": "pdf",
        "file_size": len(content),
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "content_sha256": content_sha256,
        "status": "ready",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processing_warnings": list(dict.fromkeys(warnings)),
        "vision_image_count": vision_analyzed_count,
    }


def process_document(
    document_id: str,
    filename: str | None,
    content_type: str | None,
    content: bytes,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    extension = (
        PurePosixPath(filename.replace("\\", "/")).suffix.lower().lstrip(".")
        if filename
        else ""
    )
    if extension == "pdf":
        return process_pdf_document(
            document_id,
            filename,
            content_type,
            content,
            progress_callback,
        )

    display_filename, file_type, extension = validate_document_upload(
        filename,
        content_type,
        content,
    )
    if progress_callback is not None:
        progress_callback("Extracting text...")
    text, extracted_content_type = extract_document_text(file_type, content)
    chunks = chunk_document_text(
        document_id,
        display_filename,
        text,
        extracted_content_type,
        file_type,
    )
    if progress_callback is not None:
        progress_callback("Creating searchable document index...")
    save_document(document_id, content, extension)

    try:
        build_index(document_id, chunks, EMBEDDING_MODEL)
    except (EmbeddingError, VectorStoreError, OSError, RuntimeError, ValueError):
        delete_document_files(document_id)
        raise

    return {
        "document_id": document_id,
        "filename": display_filename,
        "file_type": file_type,
        "file_size": len(content),
        "page_count": 0,
        "chunk_count": len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "content_sha256": hashlib.sha256(content).hexdigest(),
        "status": "ready",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processing_warnings": [],
        "vision_image_count": 0,
    }


def remove_document_files(document_id: str) -> None:
    delete_document_files(document_id)
