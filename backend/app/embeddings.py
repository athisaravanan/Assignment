"""Text embedders. Both return L2-normalised float vectors.

* FastEmbedder: real semantic embeddings (ONNX, CPU, no API key). The model
  (~130 MB for bge-small) is downloaded once on first use and cached.
* HashEmbedder: dependency-free hashing-trick vectors. Not semantic, but
  deterministic and instant, used for tests and as an offline fallback.
"""
import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self._model = TextEmbedding(model_name=model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class HashEmbedder:
    def __init__(self, dim: int = 384):
        self.name = f"hash:{dim}"
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[\w+#.]{2,}", text.lower()):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "big")
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


_cache: dict[str, Embedder] = {}


def get_embedder(backend: str, model: str) -> Embedder:
    """backend: 'fastembed' (default) or 'hash'. Falls back to hash if the
    model cannot be loaded (e.g. first run with no network)."""
    key = f"{backend}:{model}"
    if key not in _cache:
        if backend == "hash":
            _cache[key] = HashEmbedder()
        else:
            try:
                _cache[key] = FastEmbedder(model)
            except Exception as e:  
                import logging

                logging.getLogger("career-intel").warning(
                    "Embedding model unavailable (%s: %s); falling back to hash embeddings.", type(e).__name__, e
                )
                _cache[key] = HashEmbedder()
    return _cache[key]
