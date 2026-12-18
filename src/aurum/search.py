"""Interfaz común de recuperación: consulta en texto -> lista de SearchResult normalizados."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .config import ExperimentConfig, SearchResult
from .embeddings import Encoder
from .lexical import bm25_query_sparse
from .store import DENSE, SPARSE, CollectionNotReadyError, ProviderUnavailableError, QdrantStore

log = logging.getLogger(__name__)
SCORE_KIND = {"cosine": "cosine_similarity", "dot": "dot_product", "euclid": "euclidean_distance"}
# La fusión RRF puntúa por posición y produce empates exactos; Qdrant no fija su orden. Se piden unos
# candidatos de más y los empates se ordenan por product_id para que el ranking sea reproducible.
TIE_MARGIN = 10


def break_ties(points: list[Any], top_k: int) -> list[Any]:
    """Orden determinista: score descendente y, a igual score, product_id ascendente."""
    return sorted(points, key=lambda p: (-round(float(p.score), 6), str((p.payload or {}).get("product_id"))))[:top_k]


def brand_filter(brand: str | None) -> models.Filter | None:
    """El filtro viaja dentro de la consulta: Qdrant calcula el top-k sobre el subconjunto de esa marca."""
    if brand is None:
        return None
    return models.Filter(must=[models.FieldCondition(key="brand", match=models.MatchValue(value=brand))])


class DenseSearcher:
    def __init__(self, config: ExperimentConfig, store: QdrantStore | None = None,
                 encoder: Encoder | None = None):
        self.config = config
        self.store = store or QdrantStore(config.collection)
        self.encoder = encoder or Encoder(config.embedding)
        self.score_kind = SCORE_KIND[config.index.distance]
        self.higher_is_better = config.index.distance != "euclid"
        self.last_timing: dict[str, float] = {}
        self._checked = False

    def check_ready(self) -> None:
        if not self.store.exists():
            raise CollectionNotReadyError(f"La colección {self.store.collection} no existe. Ejecuta 'make ingest'.")
        if self.store.count() == 0:
            raise CollectionNotReadyError(f"La colección {self.store.collection} está vacía. Ejecuta 'make ingest'.")
        self._checked = True

    def search(self, query: str, top_k: int | None = None, *, brand: str | None = None,
               exact: bool = False, hnsw_ef: int | None = None) -> list[SearchResult]:
        if not query or not query.strip():
            raise ValueError("La consulta está vacía")
        t0 = time.perf_counter()
        vector = self.encoder.encode_query(query)
        t1 = time.perf_counter()
        results = self.retrieve(query, vector, top_k, brand=brand, exact=exact, hnsw_ef=hnsw_ef)
        t2 = time.perf_counter()
        self.last_timing = {"encode_ms": (t1 - t0) * 1000, "search_ms": (t2 - t1) * 1000, "total_ms": (t2 - t0) * 1000}
        return results

    def retrieve(self, query: str, vector: np.ndarray, top_k: int | None = None, *, brand: str | None = None,
                 exact: bool = False, hnsw_ef: int | None = None) -> list[SearchResult]:
        """Ruta de recuperación configurada: densa o híbrida (denso + BM25 sparse con fusión en Qdrant)."""
        if self.config.search.hybrid:
            return self.search_hybrid(query, vector, top_k, brand=brand, exact=exact, hnsw_ef=hnsw_ef)
        return self.search_vector(vector, top_k, brand=brand, exact=exact, hnsw_ef=hnsw_ef)

    def search_vector(self, vector: np.ndarray, top_k: int | None = None, *, brand: str | None = None,
                      exact: bool = False, hnsw_ef: int | None = None) -> list[SearchResult]:
        """Búsqueda densa pura (también se usa para fidelidad ANN y para duplicados)."""
        return self._query(
            dict(query=np.asarray(vector, dtype=np.float32).tolist(), using=DENSE,
                 search_params=models.SearchParams(hnsw_ef=hnsw_ef or self.config.search.hnsw_ef, exact=exact)),
            top_k, brand, score_kind=self.score_kind,
        )

    def search_hybrid(self, query: str, vector: np.ndarray, top_k: int | None = None, *, brand: str | None = None,
                      exact: bool = False, hnsw_ef: int | None = None) -> list[SearchResult]:
        """Dos candidatos en paralelo dentro de Qdrant (HNSW denso y BM25 sparse), fusionados por rango.

        El filtro de marca se aplica en cada prefetch y en la fusión: sigue formando parte de la consulta.
        Si la consulta no tiene términos léxicos útiles, se degrada explícitamente a búsqueda densa.
        """
        indices, values = bm25_query_sparse(query)
        if not indices:
            log.info("Consulta sin términos léxicos; se usa solo la ruta densa")
            return self.search_vector(vector, top_k, brand=brand, exact=exact, hnsw_ef=hnsw_ef)
        cfg = self.config.search
        flt = brand_filter(brand)
        limit = max(cfg.prefetch_limit, top_k or cfg.top_k)
        prefetch = [
            models.Prefetch(query=np.asarray(vector, dtype=np.float32).tolist(), using=DENSE, limit=limit,
                            filter=flt, params=models.SearchParams(hnsw_ef=hnsw_ef or cfg.hnsw_ef, exact=exact)),
            models.Prefetch(query=models.SparseVector(indices=indices, values=values), using=SPARSE,
                            limit=limit, filter=flt),
        ]
        fusion = models.Fusion.RRF if cfg.fusion == "rrf" else models.Fusion.DBSF
        return self._query(dict(prefetch=prefetch, query=models.FusionQuery(fusion=fusion)), top_k, brand,
                           score_kind=f"{cfg.fusion}_fusion_score", tie_break=True)

    def _query(self, kwargs: dict[str, Any], top_k: int | None, brand: str | None, *,
               score_kind: str, tie_break: bool = False) -> list[SearchResult]:
        if not self._checked:
            self.check_ready()
        top_k = top_k or self.config.search.top_k
        if top_k <= 0:
            raise ValueError("top_k debe ser positivo")
        try:
            points = self.store.client.query_points(
                collection_name=self.store.collection,
                query_filter=brand_filter(brand),
                limit=top_k + TIE_MARGIN if tie_break else top_k,
                with_payload=["record_id", "product_id", "title", "brand", "color", "catalog_version"],
                **kwargs,
            ).points
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                self._checked = False
                raise CollectionNotReadyError(f"La colección {self.store.collection} ya no existe") from exc
            raise ProviderUnavailableError(f"Qdrant respondió con error al consultar: {exc}") from exc
        except (ResponseHandlingException, OSError) as exc:
            raise ProviderUnavailableError(f"Qdrant no disponible al consultar: {exc}") from exc
        if tie_break:
            points = break_ties(points, top_k)
        if not points and brand is not None:
            log.warning("El filtro brand=%r no tiene resultados en %s", brand, self.store.collection)
        return [self._to_result(rank, p, score_kind) for rank, p in enumerate(points, start=1)]

    def _to_result(self, rank: int, point: Any, score_kind: str) -> SearchResult:
        pl = point.payload or {}
        return SearchResult(
            product_id=pl["product_id"], record_id=str(point.id), rank=rank, title=pl.get("title"),
            brand=pl.get("brand"), color=pl.get("color"), catalog_version=pl.get("catalog_version"),
            score=float(point.score), score_kind=score_kind,
            higher_is_better=self.higher_is_better or score_kind != self.score_kind,
        )
