from typing import Any

from database import get_selected_documents
from settings import MAX_RETRIEVAL_CHUNKS, MIN_RELEVANCE_SCORE
from vector_store import search_documents


class DocumentSelectionError(Exception):
    """Raised when a selected document is missing or is not ready."""


def prepare_rag_context(
    user_id: str,
    question: str,
    selected_document_ids: list[str],
) -> tuple[str | None, list[dict[str, Any]], list[str]]:
    selected_ids = list(dict.fromkeys(selected_document_ids))
    if not selected_ids:
        raise DocumentSelectionError("Select at least one file to search.")

    documents = get_selected_documents(user_id, selected_ids)
    if len(documents) != len(selected_ids):
        raise DocumentSelectionError(
            "One or more selected files are unavailable. Refresh the document list."
        )

    documents_by_id = {document["document_id"]: document for document in documents}
    chunks = search_documents(
        question,
        selected_ids,
        MAX_RETRIEVAL_CHUNKS,
        MIN_RELEVANCE_SCORE,
    )
    if not chunks:
        return None, [], selected_ids

    sources: list[dict[str, Any]] = []
    context_sections: list[str] = []
    for source_number, chunk in enumerate(chunks, start=1):
        document = documents_by_id[chunk["document_id"]]
        source_id = f"S{source_number}"
        sources.append(
            {
                "source_id": source_id,
                "document_id": chunk["document_id"],
                "filename": chunk.get("filename") or document["filename"],
                "page_number": chunk["page_number"],
                "location": chunk.get("location"),
                "excerpt": chunk["text"],
                "content_type": chunk.get("content_type", "text"),
                "metadata": chunk.get("metadata", {}),
            }
        )
        location = chunk.get("location") or f"page {chunk['page_number']}"
        context_sections.append(
            f"[{source_id}] {document['filename']} — {location} "
            f"({chunk.get('content_type', 'text')})\n{chunk['text']}"
        )

    return "\n\n".join(context_sections), sources, selected_ids
