"""Codificación densa con caché en disco. El modelo se ejecuta en local (sin LLM, sin API)."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from .config import CACHE_DIR, EmbeddingConfig

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_model(model_id: str, max_seq_length: int):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, device="cpu")
    model.max_seq_length = max_seq_length
    return model


class Encoder:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.last_encode_seconds: float = 0.0

    @property
    def model(self):
        return _load_model(self.config.model_id, self.config.max_seq_length)

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str], prefix: str, show_progress: bool = False) -> np.ndarray:
        model = self.model  # carga (y descarga) fuera del tiempo medido
        started = time.perf_counter()
        vectors = model.encode(
            [f"{prefix}{t}" for t in texts],
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        ).astype(np.float32)
        self.last_encode_seconds = time.perf_counter() - started
        return vectors

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.config.query_prefix)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text])[0]

    def encode_documents(self, texts: Sequence[str], *, cache_tag: str = "") -> np.ndarray:
        """Codifica documentos reutilizando la caché si el modelo, el prefijo y los textos coinciden."""
        key_material = json.dumps(
            {"cfg": self.config.__dict__, "tag": cache_tag,
             "texts": hashlib.sha1("␞".join(texts).encode()).hexdigest()},
            sort_keys=True,
        )
        key = hashlib.sha1(key_material.encode()).hexdigest()[:16]
        path = CACHE_DIR / f"emb_{key}.npy"
        meta_path = path.with_suffix(".json")
        if path.exists():
            vectors = np.load(path)
            if vectors.shape[0] == len(texts):
                meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                self.last_encode_seconds = float(meta.get("encode_seconds", 0.0))
                log.info("Embeddings desde caché %s", path.name)
                return vectors
        log.info("Codificando %d documentos con %s", len(texts), self.config.model_id)
        vectors = self._encode(texts, self.config.doc_prefix, show_progress=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        meta_path.write_text(json.dumps({
            "model_id": self.config.model_id, "n": len(texts), "dim": int(vectors.shape[1]),
            "encode_seconds": self.last_encode_seconds, "tag": cache_tag,
        }, indent=2))
        return vectors
