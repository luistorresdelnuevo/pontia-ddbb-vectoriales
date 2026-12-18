"""Recorrido de ingesta: catálogo -> texto -> embeddings -> Qdrant verificado."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .config import ExperimentConfig
from .data import load_catalog
from .embeddings import Encoder
from .lexical import average_doc_length, bm25_document_sparse
from .store import QdrantStore, build_payload
from .text import build_text

log = logging.getLogger(__name__)


@dataclass
class Corpus:
    records: list[dict[str, Any]]
    texts: list[str]

    @property
    def product_ids(self) -> list[str]:
        return [r["product_id"] for r in self.records]


def build_corpus(config: ExperimentConfig) -> Corpus:
    catalog = load_catalog(config.catalog)
    catalog = catalog[catalog["active"]]
    records = catalog.to_dict(orient="records")
    texts = [build_text(r, config.text_mode) for r in records]
    return Corpus(records=records, texts=texts)


_AVGDL: dict[tuple[str, str], float] = {}


def corpus_avgdl(config: ExperimentConfig) -> float:
    """Longitud media (en tokens) del catálogo base; parámetro b de BM25. Se reutiliza en los eventos."""
    key = (config.catalog, config.text_mode)
    if key not in _AVGDL:
        _AVGDL[key] = average_doc_length(build_corpus(config).texts)
    return _AVGDL[key]


def sparse_vectors(config: ExperimentConfig, texts: list[str]) -> list[tuple[list[int], list[float]]] | None:
    if not config.search.hybrid:
        return None
    avgdl = corpus_avgdl(config)
    return [bm25_document_sparse(t, avgdl) for t in texts]


def embed_corpus(config: ExperimentConfig, corpus: Corpus, encoder: Encoder | None = None) -> np.ndarray:
    encoder = encoder or Encoder(config.embedding)
    return encoder.encode_documents(corpus.texts, cache_tag=f"{config.catalog}:{config.text_mode}")


def ingest(config: ExperimentConfig, *, rebuild: bool = False, encoder: Encoder | None = None) -> dict[str, Any]:
    encoder = encoder or Encoder(config.embedding)
    corpus = build_corpus(config)
    vectors = embed_corpus(config, corpus, encoder)
    store = QdrantStore(config.collection)
    created = store.ensure_collection(vectors.shape[1], config.index, recreate=rebuild, sparse=config.search.hybrid)
    count_before = store.count()
    payloads = [
        build_payload(r, text=t, text_mode=config.text_mode, model_id=config.embedding.model_id)
        for r, t in zip(corpus.records, corpus.texts)
    ]
    started = time.perf_counter()
    written = store.upsert([r["record_id"] for r in corpus.records], vectors, payloads,
                           batch_size=config.ingest_batch_size, sparse=sparse_vectors(config, corpus.texts))
    ingest_seconds = time.perf_counter() - started
    state = store.wait_ready(len(corpus.records))
    report = {
        "collection": config.collection,
        "created": created,
        "hybrid_sparse_bm25": config.search.hybrid,
        "count_before": count_before,
        "points_written": written,
        "count_after": state["exact_count"],
        "expected": len(corpus.records),
        "encode_seconds": round(encoder.last_encode_seconds, 2),
        "ingest_seconds": round(ingest_seconds, 2),
        "status": state,
    }
    log.info("Ingesta: %s", {k: v for k, v in report.items() if k != "status"})
    return report


REINGEST_COLLECTION = "aurum_exp_reingesta"


def reingest_check(config: ExperimentConfig, *, collection: str = REINGEST_COLLECTION,
                   batch_sizes: tuple[int, ...] | None = None, encoder: Encoder | None = None) -> dict[str, Any]:
    """Demuestra que repetir la ingesta completa no cambia el recuento ni el estado.

    Usa una colección aparte con la configuración final: la colección final ya tiene aplicados los
    eventos, y reingerir el catálogo original sobre ella devolvería las bajas y desharía las
    actualizaciones (un cambio de estado legítimo, no un fallo de idempotencia).
    Pasadas: la configurada dos veces y, después, otro tamaño de lote para ver que el resultado no
    depende del batching. Tras cada pasada: recuento exacto y huella del estado (id, versión, título, activo).
    """
    encoder = encoder or Encoder(config.embedding)
    batch_sizes = batch_sizes or (config.ingest_batch_size, config.ingest_batch_size, 100)
    passes = []
    for i, batch in enumerate(batch_sizes, start=1):
        cfg = replace(config, collection=collection, ingest_batch_size=batch)
        report = ingest(cfg, encoder=encoder)
        digest, n = QdrantStore(collection).snapshot_hash()
        passes.append({"pass": i, "batch_size": batch, "created": report["created"],
                       "count_before": report["count_before"], "points_written": report["points_written"],
                       "count_after": report["count_after"], "snapshot_hash": digest, "scrolled_points": n,
                       "ingest_seconds": report["ingest_seconds"], "status": report["status"]["status"]})
        log.info("Reingesta pasada %d (lote %d): %d -> %d", i, batch, report["count_before"], report["count_after"])
    expected = len(build_corpus(config).records)
    result = {
        "collection": collection,
        "expected": expected,
        "passes": passes,
        "count_stable": all(p["count_after"] == passes[0]["count_after"] for p in passes),
        "count_matches_catalog": all(p["count_after"] == expected for p in passes),
        "state_stable": len({p["snapshot_hash"] for p in passes}) == 1,
    }
    result["idempotent"] = result["count_stable"] and result["count_matches_catalog"] and result["state_stable"]
    return result
