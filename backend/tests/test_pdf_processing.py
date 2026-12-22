import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

import embeddings
import pdf_processing
import rag_service
import vector_store
import vision_service
from pdf_processing import (
    PdfProcessingError,
    _configure_tesseract,
    chunk_pdf_pages,
    extract_pdf_pages,
    extract_visual_candidates,
)


def _pdf_bytes(pages: list[tuple[str, bytes | None]]) -> bytes:
    document = pymupdf.open()
    for text, image_bytes in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(
                pymupdf.Rect(55, 55, 540, 230),
                text,
                fontsize=12,
            )
        if image_bytes:
            page.insert_image(
                pymupdf.Rect(40, 260, 555, 760),
                stream=image_bytes,
            )
    result = document.tobytes()
    document.close()
    return result


def _scanned_page_image(text: str) -> bytes:
    image = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(image)
    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    font = ImageFont.truetype(str(arial), 84) if arial.is_file() else ImageFont.load_default()
    draw.text((70, 350), text, fill="black", font=font)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class PdfProcessingTests(unittest.TestCase):
    def test_selectable_text_page_does_not_run_ocr_and_keeps_source_metadata(self):
        content = _pdf_bytes(
            [("Selectable text " * 20, None)]
        )
        stages: list[str] = []
        with (
            self.assertLogs("pdf_processing", level="INFO") as timing_logs,
            patch("pdf_processing._ocr_image", side_effect=AssertionError("OCR should not run")),
        ):
            pages = extract_pdf_pages(content, stages.append)

        log_output = "\n".join(timing_logs.output)
        for stage in (
            "pdf_loading",
            "page_count_detection",
            "text_extraction",
            "image_region_extraction",
            "ocr",
        ):
            self.assertIn(f"stage={stage}", log_output)
        chunks = chunk_pdf_pages("d" * 32, pages, "text.pdf")
        self.assertIn("Extracting text...", stages)
        self.assertEqual(chunks[0]["content_type"], "text")
        self.assertEqual(chunks[0]["filename"], "text.pdf")
        self.assertEqual(chunks[0]["page_number"], 1)

    @unittest.skipUnless(_configure_tesseract(), "Tesseract OCR is not installed")
    def test_scanned_page_is_ocrd_with_original_page_number(self):
        content = _pdf_bytes(
            [("", _scanned_page_image("SCANNED OCR SAMPLE 4829"))]
        )
        pages = extract_pdf_pages(content)

        self.assertEqual(pages[0]["page_number"], 1)
        self.assertTrue(
            any(
                block["content_type"] == "ocr"
                and "SCANNED OCR SAMPLE 4829" in block["text"]
                for block in pages[0]["blocks"]
            ),
            pages[0]["text"],
        )

    @unittest.skipUnless(_configure_tesseract(), "Tesseract OCR is not installed")
    def test_mixed_pdf_ocr_only_adds_content_to_scanned_page(self):
        content = _pdf_bytes(
            [
                ("Selectable page " * 15, None),
                ("", _scanned_page_image("SECOND PAGE OCR 7391")),
            ]
        )
        pages = extract_pdf_pages(content)

        self.assertFalse(any(block["content_type"] == "ocr" for block in pages[0]["blocks"]))
        self.assertTrue(any(block["content_type"] == "ocr" for block in pages[1]["blocks"]))
        self.assertEqual(pages[1]["page_number"], 2)

    def test_readable_page_with_an_image_does_not_run_ocr(self):
        content = _pdf_bytes(
            [("Readable page text " * 20, _scanned_page_image("IMAGE LABEL 125"))]
        )
        with (
            patch("pdf_processing._configure_tesseract", return_value=True),
            patch("pdf_processing._ocr_image") as ocr,
        ):
            pages = extract_pdf_pages(content)

        self.assertGreaterEqual(len(pages[0]["text"]), 80)
        self.assertFalse(pages[0]["needs_ocr"])
        ocr.assert_not_called()

    def test_full_page_scan_uses_embedded_image_without_rerendering(self):
        image_output = io.BytesIO()
        Image.new("RGB", (800, 1130), "white").save(image_output, format="JPEG")
        document = pymupdf.open()
        page = document.new_page()
        page.insert_image(page.rect, stream=image_output.getvalue())
        content = document.tobytes()
        document.close()

        with (
            patch("pdf_processing._configure_tesseract", return_value=True),
            patch("pdf_processing._render_region", side_effect=AssertionError("Embedded scan should be reused")),
            patch("pdf_processing._ocr_image", return_value="Recognized scanned page content") as ocr,
        ):
            pages = extract_pdf_pages(content)

        self.assertIn("Recognized scanned page content", pages[0]["text"])
        self.assertLessEqual(max(ocr.call_args.args[0].size), 1600)

    def test_scanned_pages_are_ocrd_concurrently_in_bounded_batches(self):
        image_output = io.BytesIO()
        Image.new("RGB", (800, 1130), "white").save(image_output, format="JPEG")
        document = pymupdf.open()
        for _ in range(2):
            page = document.new_page()
            page.insert_image(page.rect, stream=image_output.getvalue())
        content = document.tobytes()
        document.close()
        active = 0
        max_active = 0
        image_sizes: list[tuple[int, int]] = []
        lock = threading.Lock()

        def fake_ocr(image):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
                image_sizes.append(image.size)
            try:
                time.sleep(0.05)
                return "Recognized content from this scanned page."
            finally:
                with lock:
                    active -= 1

        with (
            patch("pdf_processing._configure_tesseract", return_value=True),
            patch("pdf_processing._ocr_image", side_effect=fake_ocr),
        ):
            pages = extract_pdf_pages(content)

        self.assertEqual(max_active, 2)
        self.assertEqual(image_sizes, [(800, 1130), (800, 1130)])
        self.assertEqual([page["page_number"] for page in pages], [1, 2])
        self.assertTrue(
            all(
                any(block["content_type"] == "ocr" for block in page["blocks"])
                for page in pages
            )
        )

    def test_ocr_skips_orientation_probe_for_readable_result(self):
        image = Image.new("RGB", (200, 200), "white")
        with (
            patch("pdf_processing.pytesseract.image_to_string", return_value="Readable OCR result " * 5),
            patch("pdf_processing._rotate_for_ocr") as rotate,
        ):
            text = pdf_processing._ocr_image(image)

        self.assertIn("Readable OCR result", text)
        rotate.assert_not_called()

    def test_ocr_retries_orientation_when_initial_result_is_too_short(self):
        image = Image.new("RGB", (200, 200), "white")
        with (
            patch("pdf_processing.pytesseract.image_to_string", side_effect=["", "Rotated readable text"]),
            patch("pdf_processing._rotate_for_ocr", return_value=Image.new("RGB", (200, 200), "white")) as rotate,
        ):
            text = pdf_processing._ocr_image(image)

        self.assertEqual(text, "Rotated readable text")
        rotate.assert_called_once_with(image)

    def test_missing_ocr_does_not_claim_success_or_invent_text(self):
        content = _pdf_bytes(
            [("", _scanned_page_image("TEXT MUST NOT BE FABRICATED"))]
        )
        with patch("pdf_processing._configure_tesseract", return_value=False):
            pages = extract_pdf_pages(content)

        self.assertEqual(pages[0]["text"], "")
        self.assertFalse(any(block["content_type"] == "ocr" for block in pages[0]["blocks"]))
        self.assertTrue(any("Tesseract is not installed" in warning for warning in pages[0]["warnings"]))

    def test_table_content_is_chunked_with_table_type(self):
        document = pymupdf.open()
        page = document.new_page()
        page.draw_rect(pymupdf.Rect(72, 72, 360, 170), color=(0, 0, 0), width=1)
        page.draw_line((72, 105), (360, 105), color=(0, 0, 0), width=1)
        page.draw_line((72, 138), (360, 138), color=(0, 0, 0), width=1)
        page.draw_line((210, 72), (210, 170), color=(0, 0, 0), width=1)
        for position, text in [
            ((82, 95), "Item"),
            ((220, 95), "Count"),
            ((82, 128), "Books"),
            ((220, 128), "12"),
            ((82, 160), "Pens"),
            ((220, 160), "8"),
        ]:
            page.insert_text(position, text)
        content = document.tobytes()
        document.close()

        with patch.object(
            pymupdf.Page,
            "get_layout",
            side_effect=AssertionError("Table extraction should not load the layout model"),
        ):
            pages = extract_pdf_pages(content)
        table_chunks = [
            chunk
            for chunk in chunk_pdf_pages("e" * 32, pages, "table.pdf")
            if chunk["content_type"] == "table"
        ]
        self.assertTrue(table_chunks)
        self.assertIn("Books", "\n".join(chunk["text"] for chunk in table_chunks))

    def test_pdf_extraction_continues_if_table_finder_returns_no_result(self):
        content = _pdf_bytes([("Selectable text " * 20, None)])

        with patch.object(pymupdf.Page, "find_tables", return_value=None):
            pages = extract_pdf_pages(content)

        self.assertIn("Selectable text", pages[0]["text"])

    def test_embedded_image_is_rendered_with_page_and_location(self):
        content = _pdf_bytes(
            [("Photo and screenshot page " * 8, _scanned_page_image("PHOTO LABEL 125"))]
        )

        candidates = extract_visual_candidates(content)

        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["page_number"], 1)
        self.assertTrue(candidates[0]["bbox"])
        self.assertLessEqual(len(candidates[0]["image_bytes"]), 2 * 1024 * 1024)

    def test_image_candidate_rendering_is_bounded_for_long_pdfs(self):
        image = Image.new("RGB", (160, 160), "white")
        image_bytes = io.BytesIO()
        image.save(image_bytes, format="PNG")
        document = pymupdf.open()
        for _ in range(30):
            page = document.new_page()
            page.insert_image(page.rect, stream=image_bytes.getvalue())
        content = document.tobytes()
        document.close()

        with patch(
            "pdf_processing._render_region",
            wraps=pdf_processing._render_region,
        ) as render:
            candidates = extract_visual_candidates(content)

        self.assertTrue(candidates)
        self.assertLess(render.call_count, 30)

    def test_ordinary_text_pages_skip_diagram_rendering(self):
        content = _pdf_bytes([("Ordinary lecture notes " * 25, None)])

        with (
            patch("pdf_processing._page_drawing_region") as drawing_region,
            patch("pdf_processing._render_region") as render_region,
            self.assertLogs("pdf_processing", level="INFO") as timing_logs,
        ):
            candidates = extract_visual_candidates(content)

        self.assertEqual(candidates, [])
        drawing_region.assert_not_called()
        render_region.assert_not_called()
        self.assertIn("stage=image_extraction", "\n".join(timing_logs.output))

    def test_embedding_generation_duration_is_logged(self):
        class FakeModel:
            @staticmethod
            def encode(_texts, **_kwargs):
                return np.array([[1.0, 0.0]], dtype=np.float32)

        with (
            patch("embeddings._load_model", return_value=FakeModel()),
            self.assertLogs("embeddings", level="INFO") as timing_logs,
        ):
            vectors = embeddings.embed_texts(["indexed words"], "test-model")

        self.assertEqual(vectors.shape, (1, 2))
        self.assertIn(
            "stage=embedding_generation",
            "\n".join(timing_logs.output),
        )

    def test_vector_diagram_regions_are_selected_for_vision(self):
        document = pymupdf.open()
        page = document.new_page()
        page.draw_rect(pymupdf.Rect(55, 80, 540, 300), color=(0, 0, 0))
        page.draw_rect(pymupdf.Rect(90, 110, 220, 190), color=(0, 0, 0))
        page.draw_rect(pymupdf.Rect(360, 110, 490, 190), color=(0, 0, 0))
        page.draw_line((220, 150), (360, 150), color=(0, 0, 0), width=2)
        page.draw_line((275, 140), (285, 150), color=(0, 0, 0), width=2)
        page.draw_line((275, 160), (285, 150), color=(0, 0, 0), width=2)
        page.insert_text((115, 155), "Start")
        page.insert_text((385, 155), "Finish")
        content = document.tobytes()
        document.close()

        candidates = extract_visual_candidates(content)

        self.assertTrue(
            any(candidate["source_type"] == "vector_graphics" for candidate in candidates)
        )

    def test_chart_page_is_rendered_as_a_page_scoped_vector_candidate(self):
        document = pymupdf.open()
        page = document.new_page()
        page.draw_line((90, 300), (510, 300), color=(0, 0, 0), width=2)
        page.draw_line((90, 300), (90, 95), color=(0, 0, 0), width=2)
        page.draw_rect(pymupdf.Rect(150, 210, 205, 300), color=(0, 0, 0), fill=(0.2, 0.6, 0.8))
        page.draw_rect(pymupdf.Rect(250, 160, 305, 300), color=(0, 0, 0), fill=(0.8, 0.4, 0.2))
        page.draw_rect(pymupdf.Rect(350, 115, 405, 300), color=(0, 0, 0), fill=(0.3, 0.7, 0.3))
        page.insert_text((145, 325), "A")
        page.insert_text((245, 325), "B")
        page.insert_text((345, 325), "C")
        page.insert_text((70, 90), "Chart")
        content = document.tobytes()
        document.close()

        candidates = extract_visual_candidates(content)

        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["page_number"], 1)
        self.assertEqual(candidates[0]["source_type"], "vector_graphics")

    def test_vision_description_has_content_type_and_model_metadata(self):
        class FakeCompletions:
            @staticmethod
            def create(**_kwargs):
                _ = _kwargs
                _ = _kwargs
                message = type(
                    "Message",
                    (),
                    {"content": '{"kind":"chart","description":"Bar chart: A is 10."}'},
                )()
                choice = type("Choice", (), {"message": message})()
                return type("Response", (), {"choices": [choice]})()

        fake_client = type(
            "Client",
            (),
            {"chat": type("Chat", (), {"completions": FakeCompletions()})()},
        )()
        with patch.object(vision_service, "_get_client", return_value=fake_client):
            result = vision_service.describe_visual(
                {
                    "image_bytes": b"synthetic-image",
                    "mime_type": "image/jpeg",
                }
            )

        self.assertEqual(result["kind"], "chart")
        self.assertIn("Bar chart", result["description"])
        self.assertTrue(result["model"])

    def test_rag_context_keeps_chunk_source_metadata(self):
        stored_chunk = {
            "document_id": "f" * 32,
            "filename": "chart.pdf",
            "page_number": 4,
            "content_type": "chart",
            "metadata": {"bbox": [10, 20, 200, 300]},
            "text": "Beta is 18.",
        }
        with (
            patch.object(
                rag_service,
                "get_selected_documents",
                return_value=[{"document_id": "f" * 32, "filename": "chart.pdf"}],
            ) as get_selected_documents,
            patch.object(rag_service, "search_documents", return_value=[stored_chunk]),
        ):
            context, sources, selected = rag_service.prepare_rag_context(
                "test-user", "What is Beta?", ["f" * 32]
            )

        get_selected_documents.assert_called_once_with("test-user", ["f" * 32])
        self.assertIn("chart.pdf — page 4 (chart)", context)
        self.assertEqual(selected, ["f" * 32])
        self.assertEqual(sources[0]["content_type"], "chart")
        self.assertEqual(sources[0]["metadata"]["bbox"], [10, 20, 200, 300])

    def test_faiss_index_round_trip_preserves_chunk_metadata(self):
        document_id = "a" * 32
        chunks = [
            {
                "document_id": document_id,
                "filename": "sample.pdf",
                "page_number": 2,
                "content_type": "ocr",
                "metadata": {"bbox": [1, 2, 3, 4]},
                "text": "Recognized words",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_dir = root / "indexes"
            document_dir = root / "documents"
            vectors = np.array([[1.0, 0.0]], dtype=np.float32)
            with (
                patch.object(vector_store, "INDEX_STORAGE_DIR", index_dir),
                patch.object(vector_store, "DOCUMENT_STORAGE_DIR", document_dir),
                patch.object(
                    vector_store,
                    "embed_texts",
                    side_effect=[vectors, vectors],
                ),
            ):
                vector_store.build_index(document_id, chunks, "test-model")
                matches = vector_store.search_documents(
                    "Recognized words",
                    [document_id],
                    top_k=1,
                    min_score=0,
                    model_name="test-model",
                )

        self.assertEqual(matches[0]["content_type"], "ocr")
        self.assertEqual(matches[0]["page_number"], 2)
        self.assertEqual(matches[0]["filename"], "sample.pdf")
        self.assertEqual(matches[0]["metadata"]["bbox"], [1, 2, 3, 4])

    def test_empty_or_unreadable_pdf_does_not_claim_ocr_success(self):
        with self.assertRaises(PdfProcessingError):
            extract_pdf_pages(b"not a PDF")

    def test_pdf_processing_deadline_is_reported_before_page_work(self):
        content = _pdf_bytes([("Readable text " * 20, None)])

        with self.assertRaisesRegex(PdfProcessingError, "time limit"):
            extract_pdf_pages(content, deadline=time.monotonic() - 1)


if __name__ == "__main__":
    unittest.main()
