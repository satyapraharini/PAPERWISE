import io
import unittest
from unittest.mock import patch

from PIL import Image

from document_service import process_document
from file_processing import (
    DocumentProcessingError,
    chunk_document_text,
    extract_document_text,
    validate_document_upload,
)


class FileProcessingTests(unittest.TestCase):
    def test_text_formats_extract_and_keep_useful_source_locations(self):
        display_name, file_type, extension = validate_document_upload(
            r"C:\uploads\notes.md",
            "text/markdown",
            b"# Heading\nA useful note.",
        )
        text, content_type = extract_document_text(file_type, b"# Heading\nA useful note.")
        chunks = chunk_document_text("a" * 32, display_name, text, content_type, file_type)

        self.assertEqual(display_name, "notes.md")
        self.assertEqual(extension, "md")
        self.assertEqual(chunks[0]["location"], "lines 1-2")
        self.assertIn("A useful note", chunks[0]["text"])

    def test_csv_rows_are_searchable_and_cited_as_rows(self):
        text, content_type = extract_document_text(
            "csv",
            b"Name,Score\nMira,91\nArun,87\n",
        )
        chunks = chunk_document_text(
            "b" * 32,
            "scores.csv",
            text,
            content_type,
            "csv",
        )

        self.assertEqual(content_type, "table")
        self.assertEqual(chunks[0]["location"], "rows 1-3")
        self.assertIn("Mira | 91", chunks[0]["text"])

    def test_invalid_text_encoding_and_unsupported_extensions_are_rejected(self):
        with self.assertRaisesRegex(DocumentProcessingError, "UTF-8"):
            extract_document_text("text", b"\xff\xfe")
        with self.assertRaisesRegex(DocumentProcessingError, "Supported files"):
            validate_document_upload("payload.exe", "application/octet-stream", b"data")

    def test_docx_paragraphs_and_tables_are_extracted(self):
        from docx import Document

        document = Document()
        document.add_paragraph("Project summary")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Owner"
        table.cell(0, 1).text = "Mira"
        output = io.BytesIO()
        document.save(output)

        text, content_type = extract_document_text("docx", output.getvalue())

        self.assertEqual(content_type, "text")
        self.assertIn("Project summary", text)
        self.assertIn("Owner | Mira", text)

    def test_image_ocr_uses_bounded_validated_image(self):
        output = io.BytesIO()
        Image.new("RGB", (40, 30), "white").save(output, format="PNG")

        with (
            patch("file_processing._configure_tesseract", return_value=True),
            patch("file_processing._ocr_image", return_value="Recognized image words"),
        ):
            text, content_type = extract_document_text("image", output.getvalue())

        self.assertEqual(content_type, "ocr")
        self.assertEqual(text, "Recognized image words")

    def test_non_pdf_upload_builds_and_persists_a_generic_file_index(self):
        with (
            patch("document_service.build_index") as build_index,
            patch("document_service.save_document") as save_document,
            patch("document_service.EMBEDDING_MODEL", "test-model"),
        ):
            result = process_document(
                "c" * 32,
                "notes.txt",
                "text/plain",
                b"Personal assistant notes.",
            )

        self.assertEqual(result["file_type"], "text")
        self.assertEqual(result["page_count"], 0)
        self.assertEqual(result["status"], "ready")
        save_document.assert_called_once_with("c" * 32, b"Personal assistant notes.", "txt")
        build_index.assert_called_once()


if __name__ == "__main__":
    unittest.main()
