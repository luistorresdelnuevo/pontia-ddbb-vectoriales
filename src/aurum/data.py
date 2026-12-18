"""Carga y validación de los datos de Aurum Market (contrato de IDs, nulos y checksums)."""

from __future__ import annotations

import hashlib
import json
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DATA_DIR

RECORD_NAMESPACE = uuid.UUID("34ef9344-7a3f-5eb2-b30b-aceff745758d")
CATALOG_COLUMNS = [
    "record_id", "product_id", "title", "brand", "color",
    "locale", "text", "catalog_version", "active",
]
NULLABLE_TEXT = ["brand", "color", "title", "text", "locale"]


def record_id_for(product_id: str) -> str:
    """UUIDv5 estable, idéntico al del manifest: el ID del punto en Qdrant."""
    if not str(product_id).strip():
        raise ValueError("product_id vacío")
    return str(uuid.uuid5(RECORD_NAMESPACE, str(product_id)))


def clean_value(value: Any) -> Any:
    """Política única de nulos: NaN/vacío/'nan' -> None; strings con espacios recortados."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() in {"nan", "none", "null"}:
            return None
        return stripped
    return value


def normalize_brand(brand: str | None) -> str | None:
    """Forma canónica de la marca para comparar (no para el filtro exigido, que es exacto)."""
    if not brand:
        return None
    return "".join(ch for ch in brand.lower() if ch.isalnum()) or None


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=True)
    return frame.astype(object).where(frame.notna(), None).map(clean_value)


def _to_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _typed_catalog(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(CATALOG_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Columnas ausentes en el catálogo: {sorted(missing)}")
    frame = frame.copy()
    frame["catalog_version"] = frame["catalog_version"].astype(int)
    frame["active"] = frame["active"].map(_to_bool)
    frame["brand_norm"] = frame["brand"].map(normalize_brand)
    return frame


@lru_cache(maxsize=2)
def load_catalog(kind: str = "full") -> pd.DataFrame:
    files = {"full": "catalogo_productos.csv.gz", "sample": "catalogo_muestra.csv"}
    if kind not in files:
        raise ValueError(f"Catálogo desconocido: {kind!r}")
    frame = _typed_catalog(_read_csv(DATA_DIR / files[kind]))
    validate_catalog(frame)
    return frame


def validate_catalog(frame: pd.DataFrame) -> None:
    if frame["record_id"].duplicated().any():
        raise ValueError("record_id duplicado en el catálogo")
    if frame["product_id"].duplicated().any():
        raise ValueError("product_id duplicado en el catálogo")
    expected = frame["product_id"].map(record_id_for)
    bad = frame.loc[expected != frame["record_id"], "product_id"].tolist()
    if bad:
        raise ValueError(f"record_id no coincide con UUIDv5(product_id): {bad[:5]}")
    if frame["title"].isna().any():
        raise ValueError("Hay productos sin título")


def load_dev_queries() -> pd.DataFrame:
    return _read_csv(DATA_DIR / "consultas_desarrollo.csv")


def load_eval_queries() -> pd.DataFrame:
    return _read_csv(DATA_DIR / "consultas_evaluacion.csv")


def load_filtered_queries() -> pd.DataFrame:
    return _read_csv(DATA_DIR / "consultas_filtradas.csv")


def load_qrels() -> dict[str, dict[str, int]]:
    """query_id -> {product_id: relevancia graduada (E=3, S=2, C=1, I=0)}."""
    frame = _read_csv(DATA_DIR / "relevancias_desarrollo.csv")
    qrels: dict[str, dict[str, int]] = {}
    for row in frame.itertuples(index=False):
        qrels.setdefault(str(row.query_id), {})[row.product_id] = int(row.relevance)
    return qrels


def load_events() -> pd.DataFrame:
    frame = _read_csv(DATA_DIR / "eventos_catalogo.csv")
    frame["sequence"] = frame["sequence"].astype(int)
    frame["catalog_version"] = frame["catalog_version"].astype(int)
    frame["active"] = frame["active"].map(_to_bool)
    frame["operation"] = frame["operation"].str.upper()
    frame["brand_norm"] = frame["brand"].map(normalize_brand)
    return frame.sort_values("sequence").reset_index(drop=True)


def load_incoming(kind: str = "dev") -> pd.DataFrame:
    files = {"dev": "altas_desarrollo.csv", "eval": "altas_evaluacion.csv"}
    frame = _read_csv(DATA_DIR / files[kind])
    if "is_duplicate" in frame.columns:
        frame["is_duplicate"] = frame["is_duplicate"].map(_to_bool)
    frame["brand_norm"] = frame["brand"].map(normalize_brand)
    return frame


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest() -> dict[str, Any]:
    """Comprueba checksums (por nombre de fichero) y recuentos del manifest."""
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    checked: dict[str, bool] = {}
    for rel_path, expected in manifest["files"].items():
        if "/profesorado/" in rel_path:
            continue  # datos reservados: no están ni deben estar en el repositorio
        local = DATA_DIR / Path(rel_path).name
        if not local.exists():
            raise FileNotFoundError(local)
        if sha256(local) != expected:
            raise ValueError(f"Checksum distinto en {local.name}")
        checked[local.name] = True
    counts = manifest["counts"]
    observed = {
        "catalog_records": len(load_catalog("full")),
        "sample_records": len(load_catalog("sample")),
        "development_queries": len(load_dev_queries()),
        "development_qrels": sum(len(v) for v in load_qrels().values()),
        "evaluation_queries": len(load_eval_queries()),
        "filtered_queries": len(load_filtered_queries()),
        "catalog_events": len(load_events()),
        "duplicate_development_cases": len(load_incoming("dev")),
        "duplicate_evaluation_cases": len(load_incoming("eval")),
    }
    for key, value in observed.items():
        if counts[key] != value:
            raise ValueError(f"Recuento {key}: esperado {counts[key]}, observado {value}")
    return {"checksums_ok": sorted(checked), "counts": observed, "snapshot_id": manifest["snapshot_id"]}
