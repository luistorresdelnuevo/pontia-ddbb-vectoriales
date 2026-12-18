"""Configuración reproducible y contratos compartidos por todos los módulos."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "datos"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / "cache"
RESOURCE_PREFIX = "aurum_"

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class EmbeddingConfig:
    model_id: str = "intfloat/multilingual-e5-small"
    query_prefix: str = "query: "
    doc_prefix: str = "passage: "
    normalize: bool = True
    batch_size: int = 64
    max_seq_length: int = 256


@dataclass(frozen=True)
class IndexConfig:
    distance: str = "cosine"
    hnsw_m: int = 16
    ef_construct: int = 128
    full_scan_threshold: int = 1000  # KB; por debajo Qdrant puede preferir fuerza bruta
    indexing_threshold: int = 1000  # KB; garantiza que 15k vectores se indexen en HNSW
    quantization: str = "none"  # none | int8


@dataclass(frozen=True)
class SearchConfig:
    hnsw_ef: int = 128
    top_k: int = 10
    hybrid: bool = False  # denso + sparse BM25 dentro de Qdrant, fusionados con RRF
    fusion: str = "rrf"  # rrf | dbsf
    prefetch_limit: int = 50


@dataclass(frozen=True)
class DedupConfig:
    candidates: int = 5
    min_score: float = 0.90
    min_lexical: float = 0.80
    strip_seller_suffix: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    run_id: str = "final"
    retriever: str = "dense"  # dense | bm25
    catalog: str = "full"  # full | sample
    collection: str = "aurum_products"
    text_mode: str = "title_meta"
    ingest_batch_size: int = 256
    min_relevant_grade: int = 2  # E=3 y S=2 cuentan como relevantes en Recall/MRR
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Lee un YAML de configuración. Las claves ausentes toman el valor por defecto."""
    path = Path(path or os.getenv("AURUM_CONFIG", "config/final.yaml"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    nested = {
        "embedding": EmbeddingConfig,
        "index": IndexConfig,
        "search": SearchConfig,
        "dedup": DedupConfig,
    }
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in nested:
            kwargs[key] = nested[key](**(value or {}))
        else:
            kwargs[key] = value
    config = ExperimentConfig(**kwargs)
    validate_resource_name(config.collection)
    return config


def validate_resource_name(name: str) -> str:
    """Toda operación administrativa queda limitada a recursos de esta actividad."""
    if not name.startswith(RESOURCE_PREFIX):
        raise ValueError(f"El recurso {name!r} no pertenece a la actividad (prefijo {RESOURCE_PREFIX!r})")
    return name


def cleanup_allowed() -> bool:
    return os.getenv("AURUM_ALLOW_CLEANUP", "false").strip().lower() == "true"


@dataclass(frozen=True)
class SearchResult:
    """Resultado normalizado, independiente del motor."""

    product_id: str
    record_id: str
    rank: int
    title: str
    brand: str | None
    color: str | None
    catalog_version: int | None
    score: float
    score_kind: str = "cosine_similarity"
    higher_is_better: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
