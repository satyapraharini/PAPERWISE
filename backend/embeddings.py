import logging
import time
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from settings import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when the configured embedding model cannot create vectors."""


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    started_at = time.perf_counter()
    try:
        return SentenceTransformer(model_name)
    except (ImportError, OSError, RuntimeError, ValueError, ConnectionError) as error:
        raise EmbeddingError(
            f"The embedding model '{model_name}' could not be loaded. "
            "Check the model setting and internet access."
        ) from error
    finally:
        logger.info(
            "PDF stage=embedding_model_load model=%s duration_ms=%.1f",
            model_name,
            (time.perf_counter() - started_at) * 1000,
        )


def embed_texts(
    texts: list[str], model_name: str = EMBEDDING_MODEL
) -> np.ndarray:
    if not texts:
        raise EmbeddingError("There is no text to embed.")

    generation_started_at = time.perf_counter()
    try:
        vectors = _load_model(model_name).encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except EmbeddingError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise EmbeddingError("The embedding model could not encode the text.") from error
    finally:
        logger.info(
            "PDF stage=embedding_generation model=%s texts=%d duration_ms=%.1f",
            model_name,
            len(texts),
            (time.perf_counter() - generation_started_at) * 1000,
        )

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
        raise EmbeddingError("The embedding model returned invalid vectors.")
    return vectors
