"""Capa de almacenamiento sobre Qdrant (SDK nativo): esquema, ingesta idempotente y estado."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, TypeVar

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .config import ExperimentConfig, IndexConfig, cleanup_allowed, validate_resource_name
from .data import normalize_brand

log = logging.getLogger(__name__)
DENSE = "dense"
SPARSE = "bm25"
T = TypeVar("T")

PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "brand": models.PayloadSchemaType.KEYWORD,
    "brand_norm": models.PayloadSchemaType.KEYWORD,
    "product_id": models.PayloadSchemaType.KEYWORD,
    "active": models.PayloadSchemaType.BOOL,
    "catalog_version": models.PayloadSchemaType.INTEGER,
}
PAYLOAD_FIELDS = [
    "record_id", "product_id", "title", "brand", "brand_norm", "color",
    "locale", "catalog_version", "active",
]
DISTANCES = {"cosine": models.Distance.COSINE, "dot": models.Distance.DOT, "euclid": models.Distance.EUCLID}


class ProviderUnavailableError(RuntimeError):
    """Qdrant no responde: no se puede ni leer ni escribir."""


class CollectionNotReadyError(RuntimeError):
    """La colección no existe, está vacía o tiene un esquema incompatible."""


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    if size <= 0:
        raise ValueError("batch size debe ser positivo")
    for start in range(0, len(items), size):
        yield items[start:start + size]


def wait_until(probe: Callable[[], T], accept: Callable[[T], bool], *, timeout: float = 60.0,
               interval: float = 0.25, what: str = "condición") -> tuple[T, float, int]:
    """Espera acotada a que un estado sea observable. Devuelve (valor, segundos, intentos)."""
    started, attempts = time.monotonic(), 0
    while True:
        attempts += 1
        value = probe()
        elapsed = time.monotonic() - started
        if accept(value):
            return value, elapsed, attempts
        if elapsed >= timeout:
            raise TimeoutError(f"Timeout esperando {what} tras {elapsed:.1f}s; último valor={value!r}")
        time.sleep(interval)


def build_payload(row: dict[str, Any], *, text: str, text_mode: str, model_id: str) -> dict[str, Any]:
    payload = {key: row.get(key) for key in PAYLOAD_FIELDS}
    payload["brand_norm"] = normalize_brand(row.get("brand"))
    payload["catalog_version"] = int(row["catalog_version"])
    payload["active"] = bool(row["active"])
    payload["text"] = row.get("text")
    payload["embedded_text"] = text
    payload["text_mode"] = text_mode
    payload["embedding_model"] = model_id
    return payload


def _point_vector(dense: np.ndarray, sparse: tuple[list[int], list[float]] | None) -> dict[str, Any]:
    vector: dict[str, Any] = {DENSE: np.asarray(dense, dtype=np.float32).tolist()}
    if sparse is not None and sparse[0]:
        vector[SPARSE] = models.SparseVector(indices=sparse[0], values=sparse[1])
    return vector


class QdrantStore:
    def __init__(self, collection: str, *, url: str | None = None, api_key: str | None = None,
                 timeout: int = 60):
        self.collection = validate_resource_name(collection)
        self.url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        api_key = api_key if api_key is not None else (os.getenv("QDRANT_API_KEY") or "").strip() or None
        self.client = QdrantClient(url=self.url, api_key=api_key, timeout=timeout)

    # ------------------------------------------------------------------ salud
    def ping(self) -> None:
        try:
            self.client.get_collections()
        except (ResponseHandlingException, UnexpectedResponse, OSError) as exc:
            raise ProviderUnavailableError(
                f"Qdrant no responde en {self.url}. ¿Has ejecutado 'make up'? ({exc.__class__.__name__})"
            ) from exc

    def exists(self) -> bool:
        self.ping()
        return self.client.collection_exists(self.collection)

    # ------------------------------------------------------------------ esquema
    def ensure_collection(self, dim: int, index: IndexConfig, *, recreate: bool = False,
                          sparse: bool = False) -> bool:
        """Crea la colección si no existe. Devuelve True si se ha creado.

        Si existe con dimensión o métrica distintas, falla: mezclar espacios vectoriales
        corrompería el ranking. La reconstrucción exige recreate=True y limpieza permitida.
        """
        if self.exists():
            if recreate:
                self.drop()
            else:
                self._check_compatible(dim, index, sparse=sparse)
                self._ensure_payload_indexes()
                return False
        quantization = None
        if index.quantization == "int8":
            quantization = models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
            )
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=DISTANCES[index.distance])},
            hnsw_config=models.HnswConfigDiff(
                m=index.hnsw_m, ef_construct=index.ef_construct,
                full_scan_threshold=index.full_scan_threshold,
            ),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=index.indexing_threshold),
            quantization_config=quantization,
            sparse_vectors_config=(
                {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)} if sparse else None
            ),
        )
        # Índices de payload ANTES de ingerir: Qdrant los usa al construir el HNSW filtrable.
        self._ensure_payload_indexes()
        log.info("Colección %s creada (dim=%d, %s, m=%d, ef_construct=%d)", self.collection, dim,
                 index.distance, index.hnsw_m, index.ef_construct)
        return True

    def _ensure_payload_indexes(self) -> None:
        existing = self.client.get_collection(self.collection).payload_schema or {}
        for field, schema in PAYLOAD_INDEXES.items():
            if field not in existing:
                self.client.create_payload_index(self.collection, field_name=field, field_schema=schema, wait=True)

    def _check_compatible(self, dim: int, index: IndexConfig, *, sparse: bool = False) -> None:
        cfg = self.client.get_collection(self.collection).config.params
        if sparse and SPARSE not in (cfg.sparse_vectors or {}):
            raise CollectionNotReadyError(
                f"{self.collection} no tiene el vector sparse '{SPARSE}' que exige el modo híbrido. Usa --rebuild."
            )
        params = cfg.vectors
        dense = params.get(DENSE) if isinstance(params, dict) else None
        if dense is None:
            raise CollectionNotReadyError(f"{self.collection} no tiene el vector '{DENSE}'. Usa --rebuild.")
        if dense.size != dim or dense.distance != DISTANCES[index.distance]:
            raise CollectionNotReadyError(
                f"{self.collection} tiene dim={dense.size}/{dense.distance}; la configuración pide "
                f"dim={dim}/{index.distance}. Reconstruye con --rebuild (AURUM_ALLOW_CLEANUP=true)."
            )

    def drop(self) -> None:
        if not cleanup_allowed():
            raise PermissionError("Borrado desactivado: exporta AURUM_ALLOW_CLEANUP=true para permitirlo")
        validate_resource_name(self.collection)
        self.client.delete_collection(self.collection)
        log.warning("Colección %s eliminada", self.collection)

    # ------------------------------------------------------------------ escritura
    def upsert(self, ids: Sequence[str], vectors: np.ndarray, payloads: Sequence[dict[str, Any]], *,
               batch_size: int = 256, wait: bool = True, retries: int = 3,
               sparse: Sequence[tuple[list[int], list[float]]] | None = None) -> int:
        """Upsert por lotes con ID determinista: repetirlo no crea registros nuevos."""
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("ids, vectors y payloads deben tener la misma longitud")
        written = 0
        for start in range(0, len(ids), batch_size):
            stop = start + batch_size
            sparse_chunk = sparse[start:stop] if sparse is not None else [None] * len(ids[start:stop])
            points = [
                models.PointStruct(id=pid, vector=_point_vector(vec, sp), payload=pl)
                for pid, vec, pl, sp in zip(ids[start:stop], vectors[start:stop], payloads[start:stop], sparse_chunk)
            ]
            for attempt in range(1, retries + 1):
                try:
                    self.client.upsert(self.collection, points=points, wait=wait)
                    break
                except (ResponseHandlingException, UnexpectedResponse) as exc:
                    if attempt == retries:
                        raise ProviderUnavailableError(f"Fallo al escribir el lote {start}: {exc}") from exc
                    time.sleep(2 ** attempt)
            written += len(points)
        return written

    def delete_ids(self, ids: Iterable[str], *, wait: bool = True) -> None:
        self.client.delete(self.collection, points_selector=models.PointIdsList(points=list(ids)), wait=wait)

    # ------------------------------------------------------------------ lectura y estado
    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def retrieve(self, ids: Sequence[str], *, with_vectors: bool = False) -> list[models.Record]:
        return self.client.retrieve(self.collection, ids=list(ids), with_payload=True, with_vectors=with_vectors)

    def status(self) -> dict[str, Any]:
        info = self.client.get_collection(self.collection)
        return {
            "collection": self.collection,
            "status": str(info.status.value if hasattr(info.status, "value") else info.status),
            "optimizer_status": str(info.optimizer_status),
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "segments_count": info.segments_count,
            "hnsw_config": info.config.hnsw_config.model_dump(),
            "payload_schema": {k: str(v.data_type) for k, v in (info.payload_schema or {}).items()},
        }

    def wait_ready(self, expected_count: int, *, timeout: float = 300.0) -> dict[str, Any]:
        """No se aceptan consultas hasta que el recuento es el esperado y la colección está en verde."""
        def probe() -> dict[str, Any]:
            st = self.status()
            st["exact_count"] = self.count()
            return st

        def ready(st: dict[str, Any]) -> bool:
            return st["exact_count"] == expected_count and st["status"] == "green"

        state, seconds, attempts = wait_until(probe, ready, timeout=timeout, interval=1.0,
                                              what=f"{expected_count} puntos en estado green")
        state.update(wait_seconds=round(seconds, 3), wait_attempts=attempts)
        return state

    def snapshot_hash(self) -> tuple[str, int]:
        """Huella del estado (id, versión, título, activo). Sirve para demostrar idempotencia."""
        rows: list[str] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=2048, offset=offset, with_payload=["catalog_version", "title", "active"],
                with_vectors=False,
            )
            rows.extend(
                f"{p.id}|{p.payload.get('catalog_version')}|{p.payload.get('title')}|{p.payload.get('active')}"
                for p in points
            )
            if offset is None:
                break
        rows.sort()
        return hashlib.sha256("\n".join(rows).encode()).hexdigest(), len(rows)


def store_for(config: ExperimentConfig) -> QdrantStore:
    return QdrantStore(config.collection)
