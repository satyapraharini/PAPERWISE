import asyncio
import hashlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main


class DocumentUploadDeduplicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_duplicate_uploads_are_processed_once(self):
        content = b"same uploaded document"
        content_hash = hashlib.sha256(content).hexdigest()
        stored_documents = []
        process_calls = 0
        record = {
            "document_id": "a" * 32,
            "filename": "lecture.pdf",
            "file_type": "pdf",
            "file_size": len(content),
            "page_count": 1,
            "chunk_count": 1,
            "embedding_model": "test-model",
            "content_sha256": content_hash,
            "status": "ready",
            "created_at": "2026-01-01T00:00:00+00:00",
            "processing_warnings": [],
            "vision_image_count": 0,
        }

        async def run_in_threadpool(function, *args):
            nonlocal process_calls
            if function is main.list_document_metadata:
                return list(stored_documents)
            if function is main.save_document_metadata:
                stored_documents.append(dict(args[1]))
                return None
            raise AssertionError(f"Unexpected thread-pool function: {function.__name__}")

        async def run_document_processor(*_args):
            nonlocal process_calls
            process_calls += 1
            await asyncio.sleep(0.01)
            return dict(record)

        with (
            patch("main.run_in_threadpool", new=run_in_threadpool),
            patch("main._run_document_processor", new=run_document_processor),
            self.assertLogs("main", level="INFO") as timing_logs,
        ):
            first, second = await asyncio.gather(
                main._process_upload_content(
                    "b" * 32,
                    "lecture.pdf",
                    "application/pdf",
                    content,
                    user_id="test-user",
                ),
                main._process_upload_content(
                    "c" * 32,
                    "lecture.pdf",
                    "application/pdf",
                    content,
                    user_id="test-user",
                ),
            )

        self.assertEqual(process_calls, 1)
        self.assertEqual(first.document_id, second.document_id)
        self.assertFalse(main._document_upload_locks)
        self.assertFalse(main._document_upload_lock_users)
        self.assertIn(
            "stage=database_storage",
            "\n".join(timing_logs.output),
        )


if __name__ == "__main__":
    unittest.main()
