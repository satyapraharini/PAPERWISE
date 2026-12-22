import json
import logging
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import faiss

from embeddings import embed_texts
from settings import DOCUMENT_STORAGE_DIR, EMBEDDING_MODEL, INDEX_STORAGE_DIR

_DOCUMENT_ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")
_DOCUMENT_EXTENSIONS = {
    "bmp",
    "csv",
    "docx",
    "jpeg",
    "jpg",
    "md",
    "pdf",
    "png",
    "tif",
    "tiff",
    "txt",
    "webp",
}
logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when a document's saved vector index is invalid or unavailable."""


def _validated_document_id(document_id: str) -> str:
    if not _DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise VectorStoreError("The requested document identifier is invalid.")
    return document_id


def _document_path(document_id: str, extension: str = "pdf") -> Path:
    if extension not in _DOCUMENT_EXTENSIONS:
        raise VectorStoreError("The document file type is invalid.")
    return DOCUMENT_STORAGE_DIR / f"{_validated_document_id(document_id)}.{extension}"


def _index_path(document_id: str) -> Path:
    return INDEX_STORAGE_DIR / _validated_document_id(document_id)


def save_document(document_id: str, content: bytes, extension: str) -> Path:
    path = _document_path(document_id, extension)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_bytes(content)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def save_pdf(document_id: str, content: bytes) -> Path:
    return save_document(document_id, content, "pdf")


def build_index(
    document_id: str,
    chunks: list[dict[str, Any]],
    model_name: str = EMBEDDING_MODEL,
) -> None:
    document_id = _validated_document_id(document_id)
    if not chunks:
        raise VectorStoreError("There is no extractable text to index.")

    vectors = embed_texts([str(chunk["text"]) for chunk in chunks], model_name)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    final_directory = _index_path(document_id)
    final_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary_directory = final_directory.parent / f".{document_id}.{uuid.uuid4().hex}.tmp"
    temporary_directory.mkdir()
    storage_started_at = time.perf_counter()
    try:
        faiss.write_index(index, str(temporary_directory / "index.faiss"))
        (temporary_directory / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False),
            encoding="utf-8",
        )
        (temporary_directory / "manifest.json").write_text(
            json.dumps(
                {
                    "document_id": document_id,
                    "embedding_model": model_name,
                    "chunk_count": len(chunks),
                }
            ),
            encoding="utf-8",
        )
        if final_directory.exists():
            shutil.rmtree(final_directory)
        os.replace(temporary_directory, final_directory)
    except (OSError, RuntimeError, ValueError) as error:
        raise VectorStoreError("The document search index could not be saved.") from error
    finally:
        if temporary_directory.exists():
            shutil.rmtree(temporary_directory)
        logger.info(
            "PDF stage=index_storage document_id=%s chunks=%d duration_ms=%.1f",
            document_id,
            len(chunks),
            (time.perf_counter() - storage_started_at) * 1000,
        )


def load_index(
    document_id: str,
    model_name: str = EMBEDDING_MODEL,
) -> tuple[faiss.Index, list[dict[str, Any]]]:
    directory = _index_path(document_id)
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("embedding_model") != model_name:
            raise VectorStoreError(
                "The saved index uses a different embedding model. Re-upload this PDF "
                "after choosing the current model."
            )
        index = faiss.read_index(str(directory / "index.faiss"))
        chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
    except VectorStoreError:
        raise
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        raise VectorStoreError(
            "The saved PDF search index is missing or damaged."
        ) from error

    if (
        manifest.get("document_id") != document_id
        or not isinstance(chunks, list)
        or len(chunks) != index.ntotal
    ):
        raise VectorStoreError("The saved PDF search index is inconsistent.")
    return index, chunks


def search_documents(
    query: str,
    document_ids: list[str],
    top_k: int,
    min_score: float,
    model_name: str = EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    selected_ids = list(dict.fromkeys(_validated_document_id(item) for item in document_ids))
    if not selected_ids:
        return []

    query_vector = embed_texts([query], model_name)
    matches: list[dict[str, Any]] = []
    for document_id in selected_ids:
        index, chunks = load_index(document_id, model_name)
        scores, positions = index.search(query_vector, min(top_k, index.ntotal))
        for score, position in zip(scores[0], positions[0]):
            if position >= 0 and float(score) >= min_score:
                matches.append({**chunks[int(position)], "score": float(score)})

    matches.sort(key=lambda item: item["score"], reverse=True)
    return matches[:top_k]


def delete_document_files(document_id: str) -> None:
    document_paths = [
        _document_path(document_id, extension)
        for extension in _DOCUMENT_EXTENSIONS
    ]
    index_path = _index_path(document_id)
    for path in document_paths:
        path.unlink(missing_ok=True)
    if index_path.exists():
        shutil.rmtree(index_path)
