import io
import hashlib
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import re
import shutil
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import pymupdf
import pytesseract
from PIL import Image
from pytesseract import TesseractError

from settings import (
    MAX_PDF_PAGES,
    MAX_PDF_SIZE_BYTES,
    MAX_VISION_IMAGE_BYTES,
    MAX_VISION_IMAGES_PER_DOCUMENT,
)

MIN_SELECTABLE_TEXT_CHARS = 80
MIN_IMAGE_REGION_RATIO = 0.06
MAX_RENDER_PIXELS = 2400
OCR_MAX_RENDER_PIXELS = 1600
MAX_OCR_SOURCE_PIXELS = 20_000_000
OCR_WORKER_COUNT = 2
PDF_PAGE_BATCH_SIZE = 10
MAX_VISION_PAGES = 12
MAX_VISION_REGIONS_PER_PAGE = 4
MAX_PDF_CHUNKS = 2000
OCR_TIMEOUT_SECONDS = 12
OCR_ORIENTATION_TIMEOUT_SECONDS = 4
MIN_OCR_CHARS_BEFORE_ORIENTATION = 24
logger = logging.getLogger(__name__)


class PdfProcessingError(Exception):
    """Raised when a PDF cannot be safely extracted or chunked."""


class PdfTooLargeError(PdfProcessingError):
    """Raised when an uploaded PDF exceeds the configured size limit."""


def validate_pdf_upload(
    filename: str | None,
    content_type: str | None,
    content: bytes,
) -> str:
    if len(content) > MAX_PDF_SIZE_BYTES:
        raise PdfTooLargeError(
            f"PDF files must be {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB or smaller."
        )
    if not filename:
        raise PdfProcessingError("Choose a PDF file to upload.")

    normalized_name = filename.replace("\\", "/")
    display_name = PurePosixPath(normalized_name).name
    if not display_name.lower().endswith(".pdf"):
        raise PdfProcessingError("Only PDF files can be uploaded.")

    if content_type not in (None, "", "application/pdf", "application/octet-stream"):
        raise PdfProcessingError("The uploaded file must have PDF content.")
    if b"%PDF-" not in content[:1024]:
        raise PdfProcessingError("The uploaded file does not appear to be a valid PDF.")

    display_name = re.sub(r"[^\w .()\-]", "_", display_name, flags=re.UNICODE).strip()
    if not display_name or display_name in {".", ".."}:
        raise PdfProcessingError("The PDF filename is not valid.")
    return display_name


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _notify(progress_callback: Callable[[str], None] | None, message: str) -> None:
    if progress_callback is not None:
        progress_callback(message)


def check_pdf_processing_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PdfProcessingError(
            "PDF processing reached its time limit. Split the document into smaller files and try again."
        )


def _log_stage_duration(stage: str, started_at: float, **details: Any) -> None:
    logger.info(
        "PDF stage=%s duration_ms=%.1f details=%s",
        stage,
        (time.perf_counter() - started_at) * 1000,
        details,
    )


def _table_blocks(page: pymupdf.Page) -> list[dict[str, Any]]:
    try:
        table_finder = page.find_tables(use_layout=False)
    except (RuntimeError, ValueError):
        return []
    if table_finder is None:
        return []
    tables = table_finder.tables

    blocks = []
    for table in tables:
        try:
            rows = table.extract()
        except (RuntimeError, ValueError):
            continue
        if not rows or len(rows) < 2:
            continue
        formatted_rows = [
            " | ".join(clean_text(str(cell or "")) for cell in row)
            for row in rows
        ]
        table_text = "\n".join(row for row in formatted_rows if row.strip(" |"))
        if table_text:
            blocks.append(
                {
                    "text": table_text,
                    "content_type": "table",
                    "metadata": {
                        "bbox": [float(value) for value in table.bbox],
                        "row_count": len(rows),
                        "column_count": max((len(row) for row in rows), default=0),
                    },
                }
            )
    return blocks


def _image_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    page_area = max(page.rect.width * page.rect.height, 1)
    regions: list[pymupdf.Rect] = []
    seen: set[tuple[int, int, int, int]] = set()
    try:
        images = page.get_images(full=True)
    except (RuntimeError, ValueError):
        return regions

    for image in images:
        xref = int(image[0])
        try:
            rects = page.get_image_rects(xref)
        except (RuntimeError, ValueError):
            continue
        for rect in rects:
            if rect.is_empty or rect.is_infinite:
                continue
            if (rect.width * rect.height) / page_area < MIN_IMAGE_REGION_RATIO:
                continue
            key = tuple(round(value) for value in rect)
            if key not in seen:
                seen.add(key)
                regions.append(rect)
    return regions


def _render_region(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    max_pixels: int = MAX_RENDER_PIXELS,
) -> Image.Image:
    scale = min(300 / 72, max_pixels / max(rect.width, rect.height))
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        clip=rect,
        alpha=False,
    )
    with Image.open(io.BytesIO(pixmap.tobytes("png"))) as rendered:
        return rendered.convert("RGB")


def _full_page_embedded_image(
    document: pymupdf.Document,
    page: pymupdf.Page,
) -> Image.Image | None:
    try:
        images = page.get_images(full=True)
        if len(images) != 1 or int(images[0][1]) != 0:
            return None
        image_info = document.extract_image(int(images[0][0]))
        width = int(image_info["width"])
        height = int(image_info["height"])
        if (
            width < 1
            or height < 1
            or width * height > MAX_OCR_SOURCE_PIXELS
            or not image_info.get("image")
        ):
            return None
        rects = page.get_image_rects(int(images[0][0]))
        if len(rects) != 1:
            return None
        page_area = max(page.rect.width * page.rect.height, 1)
        if rects[0].width * rects[0].height / page_area < 0.95:
            return None
        page_aspect = page.rect.width / max(page.rect.height, 1)
        image_aspect = width / height
        if abs(image_aspect / page_aspect - 1) > 0.08:
            return None
        with Image.open(io.BytesIO(image_info["image"])) as embedded:
            image = embedded.convert("RGB")
        image.thumbnail(
            (OCR_MAX_RENDER_PIXELS, OCR_MAX_RENDER_PIXELS),
            Image.Resampling.LANCZOS,
        )
        return image
    except (
        Image.DecompressionBombError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
    ):
        return None


def _rotate_for_ocr(image: Image.Image) -> Image.Image:
    try:
        orientation = pytesseract.image_to_osd(
            image,
            output_type=pytesseract.Output.DICT,
            timeout=OCR_ORIENTATION_TIMEOUT_SECONDS,
        )
        rotation = int(orientation.get("rotate", 0))
    except (TesseractError, ValueError, RuntimeError):
        rotation = 0
    if rotation:
        return image.rotate(-rotation, expand=True)
    return image


def _ocr_image(image: Image.Image) -> str:
    raw_text = pytesseract.image_to_string(
        image,
        lang="eng",
        config="--psm 3",
        timeout=OCR_TIMEOUT_SECONDS,
    )
    lines = [clean_text(line) for line in raw_text.splitlines()]
    text = "\n".join(line for line in lines if line)
    if len(text) >= MIN_OCR_CHARS_BEFORE_ORIENTATION:
        return text

    corrected = _rotate_for_ocr(image)
    if corrected is image:
        return text
    rotated_text = pytesseract.image_to_string(
        corrected,
        lang="eng",
        config="--psm 3",
        timeout=OCR_TIMEOUT_SECONDS,
    )
    rotated_lines = [clean_text(line) for line in rotated_text.splitlines()]
    rotated_text = "\n".join(line for line in rotated_lines if line)
    return rotated_text if len(rotated_text) > len(text) else text


def _text_from_blocks(page: pymupdf.Page, table_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table_rects = [
        pymupdf.Rect(block["metadata"]["bbox"])
        for block in table_blocks
        if "bbox" in block.get("metadata", {})
    ]
    text_blocks = []
    for block in page.get_text("blocks", sort=True):
        if len(block) < 5 or not str(block[4]).strip():
            continue
        rect = pymupdf.Rect(block[:4])
        center = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
        if any(table_rect.contains(center) for table_rect in table_rects):
            continue
        text = clean_text(str(block[4]))
        if text:
            text_blocks.append(
                {
                    "text": text,
                    "content_type": "text",
                    "metadata": {"bbox": [float(value) for value in rect]},
                }
            )
    return text_blocks


def _ocr_needs_deduplication(ocr_text: str, existing_text: str) -> str:
    existing_lines = {
        clean_text(line).casefold()
        for line in existing_text.splitlines()
        if clean_text(line)
    }
    if not existing_lines:
        return ocr_text

    unique_lines = []
    for line in ocr_text.splitlines():
        normalized = clean_text(line)
        if not normalized:
            continue
        folded = normalized.casefold()
        if folded in existing_lines:
            continue
        line_words = set(re.findall(r"\w+", folded, flags=re.UNICODE))
        if any(
            line_words
            and len(line_words & set(re.findall(r"\w+", existing, flags=re.UNICODE)))
            / len(line_words)
            >= 0.9
            for existing in existing_lines
        ):
            continue
        unique_lines.append(normalized)
    return "\n".join(unique_lines)


def _configure_tesseract() -> bool:
    configured_path = os.getenv("TESSERACT_CMD", "").strip()
    if configured_path:
        pytesseract.pytesseract.tesseract_cmd = configured_path
        return bool(shutil.which(configured_path) or os.path.isfile(configured_path))
    executable = shutil.which("tesseract")
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable
        return True
    if os.name == "nt":
        default_path = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / (
            "Tesseract-OCR"
        ) / "tesseract.exe"
        if default_path.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(default_path)
            return True
    return False


def _page_drawing_region(page: pymupdf.Page) -> pymupdf.Rect | None:
    try:
        drawings = page.get_drawings()
    except (RuntimeError, ValueError):
        return None
    rects = [drawing.get("rect") for drawing in drawings if drawing.get("rect")]
    if len(rects) < 4:
        return None
    bounds = pymupdf.Rect(rects[0])
    for rect in rects[1:]:
        bounds |= rect
    page_area = max(page.rect.width * page.rect.height, 1)
    if (bounds.width * bounds.height) / page_area < 0.05:
        return None
    bounds = pymupdf.Rect(
        max(page.rect.x0, bounds.x0 - 24),
        max(page.rect.y0, bounds.y0 - 24),
        min(page.rect.x1, bounds.x1 + 24),
        min(page.rect.y1, bounds.y1 + 24),
    )
    return bounds & page.rect


def extract_visual_candidates(
    content: bytes,
    pages: list[dict[str, Any]] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Render bounded, deduplicated image and diagram regions for optional vision."""
    limit = MAX_VISION_IMAGES_PER_DOCUMENT
    if limit == 0:
        return []

    _notify(progress_callback, "Selecting visual pages for analysis...")
    candidates_by_bucket: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    seen_rendered: set[str] = set()
    seen_embedded: set[str] = set()
    image_extraction_started = time.perf_counter()
    processed_pages = 0
    try:
        pdf_loading_started = time.perf_counter()
        document = pymupdf.open(stream=content, filetype="pdf")
        _log_stage_duration("pdf_loading_for_images", pdf_loading_started)
        with document:
            page_count_started = time.perf_counter()
            page_count = document.page_count
            _log_stage_duration(
                "page_count_detection_for_images",
                page_count_started,
                pages=page_count,
            )
            page_candidates: list[tuple[int, str, bool]] = []
            for page_index in range(page_count):
                check_pdf_processing_deadline(deadline)
                page_data = pages[page_index] if pages and page_index < len(pages) else {}
                page = document.load_page(page_index)
                page_text = str(
                    page_data.get("text", "")
                    if page_data
                    else page.get_text("text")
                )
                visual_terms = re.findall(
                    r"\b(?:chart|graph|figure|diagram|flowchart|table|plot)\b",
                    page_text,
                    flags=re.IGNORECASE,
                )
                try:
                    embedded_images = page.get_images(full=True)
                except (RuntimeError, ValueError):
                    embedded_images = []
                has_embedded_images = bool(embedded_images)
                has_ocr_text = any(
                    block.get("content_type") == "ocr"
                    for block in page_data.get("blocks", [])
                )
                full_page_ocr_scan = (
                    page_data.get("needs_ocr")
                    and has_ocr_text
                    and any(
                        region.width * region.height
                        / max(page.rect.width * page.rect.height, 1)
                        >= 0.95
                        for region in page_data.get("image_regions", [])
                    )
                )
                if (
                    visual_terms
                    or (has_embedded_images and not full_page_ocr_scan)
                    or page_data.get("needs_ocr")
                    and not has_ocr_text
                    or len(page_text.strip()) < MIN_SELECTABLE_TEXT_CHARS * 3
                ):
                    page_candidates.append(
                        (page_index, page_text, bool(visual_terms))
                    )

            if len(page_candidates) > MAX_VISION_PAGES:
                if MAX_VISION_PAGES == 1:
                    sample_indices = [len(page_candidates) // 2]
                else:
                    sample_indices = [
                        round(
                            index
                            * (len(page_candidates) - 1)
                            / (MAX_VISION_PAGES - 1)
                        )
                        for index in range(MAX_VISION_PAGES)
                    ]
                page_candidates = [page_candidates[index] for index in sample_indices]

            if not page_candidates:
                return []

            if len(page_candidates) > MAX_VISION_PAGES:
                sample_indices = (
                    [len(page_candidates) // 2]
                    if MAX_VISION_PAGES == 1
                    else [
                        round(
                            index
                            * (len(page_candidates) - 1)
                            / (MAX_VISION_PAGES - 1)
                        )
                        for index in range(MAX_VISION_PAGES)
                    ]
                )
                page_candidates = [page_candidates[index] for index in sample_indices]

            bucket_count = min(limit, len(page_candidates))
            bucket_capacity = max(1, math.ceil(limit / bucket_count))
            for candidate_index, (page_index, page_text, has_visual_terms) in enumerate(
                page_candidates
            ):
                check_pdf_processing_deadline(deadline)
                page = document.load_page(page_index)
                processed_pages += 1
                page_number = page_index + 1
                _notify(
                    progress_callback,
                    f"Preparing visual content from page {page_number} of {page_count}...",
                )
                regions: list[tuple[pymupdf.Rect, str, dict[str, int]]] = []
                try:
                    embedded_images = page.get_images(full=True)[
                        :MAX_VISION_REGIONS_PER_PAGE
                    ]
                except (RuntimeError, ValueError):
                    embedded_images = []
                for embedded in embedded_images:
                    if len(regions) >= MAX_VISION_REGIONS_PER_PAGE:
                        break
                    check_pdf_processing_deadline(deadline)
                    try:
                        extracted = document.extract_image(int(embedded[0]))
                    except (RuntimeError, ValueError):
                        continue
                    if extracted["width"] < 64 or extracted["height"] < 64:
                        continue
                    embedded_digest = hashlib.sha256(extracted["image"]).hexdigest()
                    if embedded_digest in seen_embedded:
                        continue
                    try:
                        rects = page.get_image_rects(int(embedded[0]))
                    except (RuntimeError, ValueError):
                        continue
                    found_region = False
                    for rect in rects:
                        area_ratio = (
                            rect.width * rect.height
                            / max(page.rect.width * page.rect.height, 1)
                        )
                        if (
                            rect.is_empty
                            or rect.is_infinite
                            or area_ratio < MIN_IMAGE_REGION_RATIO
                        ):
                            continue
                        if len(regions) >= MAX_VISION_REGIONS_PER_PAGE:
                            break
                        regions.append(
                            (
                                rect,
                                "embedded_image",
                                {
                                    "width": int(extracted["width"]),
                                    "height": int(extracted["height"]),
                                },
                            )
                        )
                        found_region = True
                    if found_region:
                        seen_embedded.add(embedded_digest)

                check_pdf_processing_deadline(deadline)
                drawing_region = (
                    _page_drawing_region(page)
                    if len(regions) < MAX_VISION_REGIONS_PER_PAGE
                    else None
                )
                if drawing_region is not None:
                    regions.append((drawing_region, "vector_graphics", {}))
                bucket = min(
                    bucket_count - 1,
                    candidate_index * bucket_count // len(page_candidates),
                )
                for rect, source_type, image_size in regions:
                    check_pdf_processing_deadline(deadline)
                    try:
                        image = _render_region(page, rect)
                        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                        output = io.BytesIO()
                        quality = 88
                        image.save(output, format="JPEG", quality=quality, optimize=True)
                        while output.tell() > MAX_VISION_IMAGE_BYTES and quality > 40:
                            output = io.BytesIO()
                            quality -= 10
                            image.save(
                                output,
                                format="JPEG",
                                quality=quality,
                                optimize=True,
                            )
                        if output.tell() > MAX_VISION_IMAGE_BYTES:
                            continue
                    except (OSError, RuntimeError, ValueError):
                        continue

                    image_bytes = output.getvalue()
                    digest = hashlib.sha256(image_bytes).hexdigest()
                    if digest in seen_rendered:
                        continue
                    seen_rendered.add(digest)
                    page_area = max(page.rect.width * page.rect.height, 1)
                    area_ratio = rect.width * rect.height / page_area
                    score = (
                        area_ratio
                        + (5 if has_visual_terms else 0)
                        + (0.25 if source_type == "vector_graphics" else 0)
                    )
                    candidate = {
                        "page_number": page_number,
                        "bbox": [float(value) for value in rect],
                        "source_type": source_type,
                        "embedded_size": image_size,
                        "image_bytes": image_bytes,
                        "mime_type": "image/jpeg",
                    }
                    bucket_candidates = candidates_by_bucket.setdefault(bucket, [])
                    bucket_candidates.append((score, candidate))
                    bucket_candidates.sort(key=lambda item: item[0], reverse=True)
                    del bucket_candidates[bucket_capacity:]
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfProcessingError(
            "The PDF image regions could not be read."
        ) from error
    finally:
        _log_stage_duration(
            "image_extraction",
            image_extraction_started,
            pages_scanned=processed_pages,
            candidates=sum(len(items) for items in candidates_by_bucket.values()),
        )
    candidates = [
        item
        for bucket_candidates in candidates_by_bucket.values()
        for item in bucket_candidates
    ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in candidates[:limit]]


def extract_pdf_pages(
    content: bytes,
    progress_callback: Callable[[str], None] | None = None,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    _notify(progress_callback, "Extracting text...")
    pdf_loading_started = time.perf_counter()
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
        _log_stage_duration("pdf_loading", pdf_loading_started)
        with document:
            if document.is_encrypted:
                raise PdfProcessingError("Password-protected PDFs are not supported.")
            page_count_started = time.perf_counter()
            page_count = document.page_count
            _log_stage_duration(
                "page_count_detection",
                page_count_started,
                pages=page_count,
            )
            if page_count > MAX_PDF_PAGES:
                raise PdfProcessingError(
                    f"PDFs may contain at most {MAX_PDF_PAGES} pages."
                )
            pages: list[dict[str, Any]] = []
            text_extraction_started = time.perf_counter()
            image_region_started = time.perf_counter()
            image_region_count = 0
            for batch_start in range(0, page_count, PDF_PAGE_BATCH_SIZE):
                check_pdf_processing_deadline(deadline)
                batch_end = min(batch_start + PDF_PAGE_BATCH_SIZE, page_count)
                _notify(
                    progress_callback,
                    f"Extracting text (pages {batch_start + 1}-{batch_end} of {page_count})...",
                )
                for page_index in range(batch_start, batch_end):
                    check_pdf_processing_deadline(deadline)
                    page_started = time.perf_counter()
                    page = document.load_page(page_index)
                    table_started = time.perf_counter()
                    tables = _table_blocks(page)
                    table_elapsed_ms = (time.perf_counter() - table_started) * 1000
                    text_started = time.perf_counter()
                    text_blocks = _text_from_blocks(page, tables)
                    text_elapsed_ms = (time.perf_counter() - text_started) * 1000
                    native_text = "\n".join(
                        block["text"] for block in text_blocks + tables
                    )
                    image_started = time.perf_counter()
                    image_regions = (
                        _image_regions(page)
                        if len(native_text) < MIN_SELECTABLE_TEXT_CHARS * 3
                        else []
                    )
                    image_elapsed_ms = (time.perf_counter() - image_started) * 1000
                    image_region_count += len(image_regions)
                    needs_page_ocr = len(native_text) < MIN_SELECTABLE_TEXT_CHARS or (
                        any(
                            rect.width * rect.height
                            >= page.rect.width * page.rect.height * 0.65
                            for rect in image_regions
                        )
                        and len(native_text) < MIN_SELECTABLE_TEXT_CHARS * 3
                    )
                    pages.append(
                        {
                            "page_number": page_index + 1,
                            "text": native_text,
                            "blocks": text_blocks + tables,
                            "needs_ocr": needs_page_ocr,
                            "image_regions": image_regions,
                            "warnings": [],
                        }
                    )
                    logger.info(
                        "PDF page=%d stage=extraction table_detection_ms=%.1f "
                        "text_ms=%.1f image_region_ms=%.1f total_ms=%.1f",
                        page_index + 1,
                        table_elapsed_ms,
                        text_elapsed_ms,
                        image_elapsed_ms,
                        (time.perf_counter() - page_started) * 1000,
                    )
            _log_stage_duration(
                "text_extraction",
                text_extraction_started,
                pages=page_count,
            )
            _log_stage_duration(
                "image_region_extraction",
                image_region_started,
                regions=image_region_count,
            )

            _notify(progress_callback, "Detecting scanned pages...")
            ocr_page_numbers = [
                page["page_number"] for page in pages if page["needs_ocr"]
            ]
            ocr_started = time.perf_counter()
            if ocr_page_numbers:
                tesseract_available = _configure_tesseract()
                if not tesseract_available:
                    for page_number in ocr_page_numbers:
                        pages[page_number - 1]["warnings"].append(
                            "Tesseract is not installed; OCR was unavailable for this page."
                        )
                else:
                    with ThreadPoolExecutor(
                        max_workers=OCR_WORKER_COUNT,
                        thread_name_prefix="paperwise-ocr",
                    ) as ocr_executor:
                        for batch_start in range(
                            0,
                            len(ocr_page_numbers),
                            OCR_WORKER_COUNT,
                        ):
                            check_pdf_processing_deadline(deadline)
                            batch_pages = ocr_page_numbers[
                                batch_start : batch_start + OCR_WORKER_COUNT
                            ]
                            prepared = []
                            for page_number in batch_pages:
                                check_pdf_processing_deadline(deadline)
                                page_index = page_number - 1
                                page_data = pages[page_index]
                                page = document.load_page(page_index)
                                _notify(
                                    progress_callback,
                                    f"Processing scanned pages: {page_number} of {page_count}...",
                                )
                                page_started = time.perf_counter()
                                try:
                                    image = _full_page_embedded_image(document, page)
                                    image_source = (
                                        "embedded_full_page"
                                        if image is not None
                                        else "rendered_page"
                                    )
                                    if image is None:
                                        image = _render_region(
                                            page,
                                            page.rect,
                                            OCR_MAX_RENDER_PIXELS,
                                        )
                                except (
                                    OSError,
                                    RuntimeError,
                                    TesseractError,
                                    ValueError,
                                ):
                                    page_data["warnings"].append(
                                        f"OCR could not process page {page_number}."
                                    )
                                    _log_stage_duration(
                                        "ocr_page",
                                        page_started,
                                        page=page_number,
                                        image_source="preparation_failed",
                                    )
                                    continue
                                prepared.append(
                                    (
                                        page_number,
                                        page_data,
                                        page.rect,
                                        image_source,
                                        page_started,
                                        ocr_executor.submit(_ocr_image, image),
                                    )
                                )

                            for item in prepared:
                                (
                                    page_number,
                                    page_data,
                                    page_rect,
                                    image_source,
                                    page_started,
                                    future,
                                ) = item
                                try:
                                    recognized = future.result()
                                except (
                                    OSError,
                                    RuntimeError,
                                    TesseractError,
                                    ValueError,
                                ):
                                    page_data["warnings"].append(
                                        f"OCR could not process page {page_number}."
                                    )
                                    continue
                                finally:
                                    _log_stage_duration(
                                        "ocr_page",
                                        page_started,
                                        page=page_number,
                                        image_source=image_source,
                                    )
                                check_pdf_processing_deadline(deadline)
                                recognized = _ocr_needs_deduplication(
                                    recognized,
                                    page_data["text"],
                                )
                                if recognized:
                                    page_data["blocks"].append(
                                        {
                                            "text": recognized,
                                            "content_type": "ocr",
                                            "metadata": {
                                                "bbox": [float(value) for value in page_rect],
                                            },
                                        }
                                    )
                                page_data["text"] = "\n".join(
                                    block["text"] for block in page_data["blocks"]
                                )
                                if not any(
                                    block["content_type"] == "ocr"
                                    for block in page_data["blocks"]
                                ):
                                    page_data["warnings"].append(
                                        f"OCR extracted no readable text from page {page_number}."
                                    )
            _log_stage_duration(
                "ocr",
                ocr_started,
                pages_needing_ocr=len(ocr_page_numbers),
            )
    except PdfProcessingError:
        raise
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        raise PdfProcessingError(
            "The PDF could not be opened. It may be damaged or unreadable."
        ) from error

    return pages


def chunk_pdf_pages(
    document_id: str,
    pages: list[dict[str, Any]],
    filename: str = "",
    max_chars: int = 1000,
    overlap_chars: int = 150,
    progress_callback: Callable[[str], None] | None = None,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    if max_chars < 1 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("Chunk size and overlap settings are invalid.")

    chunks: list[dict[str, Any]] = []
    for page_index, page in enumerate(pages):
        check_pdf_processing_deadline(deadline)
        if page_index % PDF_PAGE_BATCH_SIZE == 0:
            batch_end = min(page_index + PDF_PAGE_BATCH_SIZE, len(pages))
            _notify(
                progress_callback,
                f"Preparing searchable text (pages {page_index + 1}-{batch_end} of {len(pages)})...",
            )
        page_number = int(page["page_number"])
        blocks = page.get("blocks") or [
            {
                "text": page.get("text", ""),
                "content_type": page.get("content_type", "text"),
                "metadata": {},
            }
        ]
        page_chunk_number = 0
        for block in blocks:
            content_type = str(block.get("content_type", "text"))
            raw_text = str(block.get("text", ""))
            if content_type == "table":
                lines = [clean_text(line) for line in raw_text.splitlines()]
                text = "\n".join(line for line in lines if line)
            else:
                text = clean_text(raw_text)
            if not text:
                continue

            start = 0
            while start < len(text):
                check_pdf_processing_deadline(deadline)
                end = min(start + max_chars, len(text))
                if end < len(text):
                    boundary = text.rfind(" ", start + (max_chars * 3 // 4), end)
                    if boundary > start:
                        end = boundary

                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append(
                        {
                            "chunk_id": (
                                f"{document_id}:p{page_number}:"
                                f"{content_type}:{page_chunk_number}"
                            ),
                            "document_id": document_id,
                            "filename": filename,
                            "page_number": page_number,
                            "content_type": content_type,
                            "metadata": dict(block.get("metadata") or {}),
                            "text": chunk_text,
                        }
                    )
                    page_chunk_number += 1
                    if len(chunks) > MAX_PDF_CHUNKS:
                        raise PdfProcessingError(
                            f"PDF exceeds the searchable content limit of {MAX_PDF_CHUNKS} chunks. "
                            "Split the document into smaller files."
                        )

                if end >= len(text):
                    break
                start = max(start + 1, end - overlap_chars)

    if not chunks:
        raise PdfProcessingError(
            "There is no searchable text, OCR, table, or image description to index."
        )
    return chunks
