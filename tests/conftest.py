"""Fixtures compartidas.

- Ningún test carga el modelo de embeddings: se usa `FakeEncoder` (hashing de tokens, determinista).
- Los tests marcados `qdrant` usan SOLO colecciones `aurum_test_*`, creadas y borradas aquí.
  Si Qdrant no responde, se saltan (no fallan).
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence

import numpy as np
import pytest

from aurum.config import EmbeddingConfig, IndexConfig
from aurum.embeddings import Encoder
from aurum.store import ProviderUnavailableError, QdrantStore

DIM = 64
TEST_PREFIX = "aurum_test_"
_TOKEN = re.compile(r"\w+", re.UNICODE)


def unit_vectors(n: int, dim: int = DIM, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class FakeEncoder(Encoder):
    """Imita la interfaz de aurum.embeddings.Encoder sin cargar ningún modelo.

    Bolsa de tokens con hashing a DIM dimensiones + normalización L2: textos que comparten
    palabras quedan cerca, así que buscar por el título de un producto lo devuelve arriba.
    """

    def __init__(self, dim: int = DIM):
        super().__init__(EmbeddingConfig(model_id="fake/hashing-encoder"))
        self._dim = dim

    @property
    def model(self):  # pragma: no cover - si algo lo pide, el test debe fallar de forma clara
        raise AssertionError("Los tests no deben cargar el modelo real")

    @property
    def dimension(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.sha1(tok.encode()).digest()[:8], "little")
            vec[h % self._dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = np.linalg.norm(vec)
        if norm == 0:
            vec[0], norm = 1.0, 1.0
        return vec / norm

    def _encode(self, texts: Sequence[str], prefix: str, show_progress: bool = False) -> np.ndarray:
        # El prefijo se ignora a propósito: query y passage comparten espacio en el encoder falso.
        # Igual que el Encoder real (f"{prefix}{t}"), un None se convierte en el texto "None".
        return np.stack([self._vector(f"{t}") for t in texts]).astype(np.float32)

    def encode_documents(self, texts: Sequence[str], *, cache_tag: str = "") -> np.ndarray:
        return self._encode(texts, self.config.doc_prefix)  # sin caché en disco


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture(scope="session")
def qdrant_available() -> bool:
    try:
        QdrantStore(f"{TEST_PREFIX}probe", timeout=3).ping()
        return True
    except ProviderUnavailableError:
        return False


@pytest.fixture
def make_store(qdrant_available, monkeypatch):
    """Fábrica de colecciones efímeras aurum_test_<nombre>_<aleatorio>; se borran al terminar."""
    if not qdrant_available:
        pytest.skip("Qdrant no responde (make up)")
    created: list[QdrantStore] = []

    def factory(name: str, dim: int = DIM, index: IndexConfig | None = None) -> QdrantStore:
        collection = f"{TEST_PREFIX}{name}_{uuid.uuid4().hex[:8]}"
        assert collection.startswith(TEST_PREFIX)
        store = QdrantStore(collection)
        store.ensure_collection(dim, index or IndexConfig())
        created.append(store)
        return store

    yield factory

    monkeypatch.setenv("AURUM_ALLOW_CLEANUP", "true")
    for store in created:
        assert store.collection.startswith(TEST_PREFIX)  # nunca tocar aurum_products ni aurum_exp_*
        if store.client.collection_exists(store.collection):
            store.drop()


def make_payloads(n: int, brands: Sequence[str | None] | None = None) -> tuple[list[str], list[dict]]:
    """IDs UUIDv5 deterministas y payloads mínimos para tests de almacenamiento."""
    from aurum.data import record_id_for

    ids, payloads = [], []
    for i in range(n):
        pid = f"TEST-{i:05d}"
        brand = brands[i] if brands is not None else None
        ids.append(record_id_for(pid))
        payloads.append({
            "record_id": ids[-1], "product_id": pid, "title": f"Producto de prueba {i}",
            "brand": brand, "color": None, "catalog_version": 1, "active": True,
        })
    return ids, payloads
