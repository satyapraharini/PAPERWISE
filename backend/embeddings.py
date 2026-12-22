
import logging
import time
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from settings import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when the embedding model cannot create vectors."""


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> TextEmbedding:
    started_at = time.perf_counter()
    try:
        return TextEmbedding(model_name=model_name)
    except Exception as error:
        raise EmbeddingError(
            f"Could not load embedding model: {model_name}"
        ) from error
    finally:
        logger.info(
            "Embedding model load: %.1f ms",
            (time.perf_counter() - started_at) * 1000,
        )


def embed_texts(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL,
) -> np.ndarray:
    if not texts:
        raise EmbeddingError("There is no text to embed.")

    started_at = time.perf_counter()

    try:
        model = _load_model(model_name)
        vectors = np.asarray(
            list(model.embed(texts, batch_size=16)),
            dtype=np.float32,
        )

        # Normalize vectors for FAISS inner-product similarity search.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-12)

    except Exception as error:
        raise EmbeddingError(
            "The embedding model could not encode the text."
        ) from error

    logger.info(
        "Embedding generation: %d texts, %.1f ms",
        len(texts),
        (time.perf_counter() - started_at) * 1000,
    )

    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(texts)
        or vectors.shape[1] != 384
    ):
        raise EmbeddingError("The embedding model returned invalid vectors.")

    return vectors
