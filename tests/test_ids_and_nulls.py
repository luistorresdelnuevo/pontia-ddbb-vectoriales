"""Contrato de IDs (UUIDv5 del manifest) y política única de nulos."""

from __future__ import annotations

import json
import math
import re
import uuid

import pandas as pd
import pytest

from aurum.config import DATA_DIR
from aurum.data import (RECORD_NAMESPACE, clean_value, load_catalog, normalize_brand, record_id_for,
                        validate_catalog)
from aurum.store import build_payload
from aurum.text import TEXT_MODES, build_text

_NAN_WORD = re.compile(r"\bnan\b", re.IGNORECASE)
_EMPTY_FIELD = re.compile(r"\b(Marca|Color):\s*(\.|$|None\b|nan\b)", re.IGNORECASE)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_catalog("sample")


# ------------------------------------------------------------------ IDs
def test_namespace_matches_manifest():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    declared = re.search(r"namespace=([0-9a-f-]{36})", manifest["selection"]["record_id"]).group(1)
    assert uuid.UUID(declared) == RECORD_NAMESPACE


def test_record_id_matches_sample_catalog(sample):
    assert len(sample) == 1500
    for row in sample.itertuples(index=False):
        assert record_id_for(row.product_id) == row.record_id


def test_record_id_is_deterministic_and_v5():
    rid = record_id_for("B000G3T55M")
    assert rid == record_id_for("B000G3T55M")
    assert uuid.UUID(rid).version == 5
    with pytest.raises(ValueError):
        record_id_for("   ")


def test_validate_catalog_detects_broken_record_id(sample):
    broken = sample.head(20).copy()
    broken.loc[broken.index[3], "record_id"] = str(uuid.uuid4())
    with pytest.raises(ValueError, match="UUIDv5"):
        validate_catalog(broken)


def test_validate_catalog_detects_duplicates(sample):
    dup = pd.concat([sample.head(5), sample.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicado"):
        validate_catalog(dup)


# ------------------------------------------------------------------ nulos
@pytest.mark.parametrize("raw", [None, float("nan"), "", "   ", "nan", "NaN", " nan ", "None", "null"])
def test_clean_value_maps_missing_to_none(raw):
    assert clean_value(raw) is None


@pytest.mark.parametrize("raw, expected", [(" NIKE ", "NIKE"), ("Banana", "Banana"), (3, 3), (False, False)])
def test_clean_value_keeps_real_values(raw, expected):
    assert clean_value(raw) == expected


def test_sample_has_no_literal_nan(sample):
    for col in ("brand", "color", "title", "locale"):
        values = sample[col].tolist()
        assert not any(isinstance(v, float) and math.isnan(v) for v in values), col
        assert not any(isinstance(v, str) and v.strip().lower() in {"", "nan"} for v in values), col
    assert sample["brand"].isna().sum() > 0  # la muestra sí tiene marcas ausentes (caso a cubrir)


ROWS_WITHOUT_META = [
    {"title": "Taladro percutor 18V", "brand": None, "color": None, "text": "Taladro percutor 18V con batería"},
    {"title": "Taladro percutor 18V", "brand": "", "color": "", "text": None},
    {"title": "Taladro percutor 18V", "brand": clean_value("nan"), "color": clean_value(float("nan")), "text": ""},
]


@pytest.mark.parametrize("mode", TEXT_MODES)
@pytest.mark.parametrize("row", ROWS_WITHOUT_META)
def test_build_text_omits_missing_fields(row, mode):
    text = build_text(row, mode)
    assert text.startswith("Taladro percutor 18V")
    assert not _NAN_WORD.search(text)
    assert not _EMPTY_FIELD.search(text)
    assert "None" not in text


@pytest.mark.parametrize("mode", TEXT_MODES)
def test_build_text_on_sample_rows_without_brand_or_color(sample, mode):
    rows = sample[sample["brand"].isna() | sample["color"].isna()].to_dict(orient="records")
    assert rows
    for row in rows:
        text = build_text(row, mode)
        assert text, row["product_id"]
        assert not _EMPTY_FIELD.search(text), (row["product_id"], text[:120])
        if not _NAN_WORD.search(row["title"] or ""):
            assert not _NAN_WORD.search(text), (row["product_id"], text[:120])


@pytest.mark.parametrize("mode", [m for m in TEXT_MODES if m != "raw_text"])
def test_build_text_cleans_empty_fields_from_incoming(mode):
    """Las altas traen 'Marca: .' en el texto; solo raw_text lo conserva (es el texto de partida literal)."""
    from aurum.data import load_incoming

    for row in load_incoming("dev").to_dict(orient="records"):
        assert not _EMPTY_FIELD.search(build_text(row, mode)), row["incoming_id"]


def test_build_text_title_meta_includes_present_fields():
    text = build_text({"title": "Zapatillas", "brand": "NIKE", "color": "Negro"}, "title_meta")
    assert text == "Zapatillas. Marca: NIKE. Color: Negro"


def test_build_text_unknown_mode():
    with pytest.raises(ValueError):
        build_text({"title": "x"}, "no_existe")


def test_payload_keeps_none_not_string(sample):
    row = sample[sample["brand"].isna()].iloc[0].to_dict()
    payload = build_payload(row, text=build_text(row, "title_meta"), text_mode="title_meta", model_id="fake")
    assert payload["brand"] is None and payload["brand_norm"] is None
    assert payload["record_id"] == record_id_for(payload["product_id"])
    assert isinstance(payload["catalog_version"], int) and isinstance(payload["active"], bool)


def test_normalize_brand():
    assert normalize_brand("SAMSUNG") == normalize_brand("Samsung ") == "samsung"
    assert normalize_brand(None) is None and normalize_brand("") is None
