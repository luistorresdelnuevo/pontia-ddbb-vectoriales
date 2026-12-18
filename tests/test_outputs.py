"""Formato de los artefactos entregables en outputs/. Se saltan si aún no se han generado."""

from __future__ import annotations

import csv
import json

import pytest

from aurum.config import OUTPUT_DIR
from aurum.data import load_catalog, load_eval_queries, load_events, load_incoming

SEARCH_COLUMNS = ["evaluation_id", "rank", "product_id", "score"]
DUP_COLUMNS = ["incoming_id", "predicted_duplicate", "matched_product_id", "score"]


def _read(name: str) -> tuple[list[str], list[dict]]:
    path = OUTPUT_DIR / name
    if not path.exists():
        pytest.skip(f"{name} aún no generado (make eval / make dups)")
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_resultados_busqueda_format():
    columns, rows = _read("resultados_busqueda.csv")
    assert columns == SEARCH_COLUMNS
    eval_ids = set(load_eval_queries()["evaluation_id"])
    valid = set(load_catalog("full")["product_id"]) | set(load_events()["product_id"])
    by_query: dict[str, list[dict]] = {}
    for r in rows:
        by_query.setdefault(r["evaluation_id"], []).append(r)
    assert set(by_query) == eval_ids and len(rows) == 10 * len(eval_ids)
    for qid, hits in by_query.items():
        assert [int(h["rank"]) for h in hits] == list(range(1, 11)), qid
        pids = [h["product_id"] for h in hits]
        assert len(set(pids)) == 10, qid
        assert set(pids) <= valid, qid
        scores = [float(h["score"]) for h in hits]
        assert scores == sorted(scores, reverse=True), qid


def test_resultados_duplicados_format():
    columns, rows = _read("resultados_duplicados.csv")
    assert columns == DUP_COLUMNS
    incoming = load_incoming("eval")["incoming_id"].tolist()
    assert [r["incoming_id"] for r in rows] == incoming
    catalog = set(load_catalog("full")["product_id"]) | set(load_events()["product_id"])
    for r in rows:
        assert r["predicted_duplicate"] in {"true", "false"}, r
        float(r["score"])
        if r["predicted_duplicate"] == "true":
            assert r["matched_product_id"] in catalog, r  # positivo => candidato concreto y válido
        else:
            assert r["matched_product_id"] == "", r


def test_metricas_desarrollo_keys():
    path = OUTPUT_DIR / "metricas_desarrollo.json"
    if not path.exists():
        pytest.skip("metricas_desarrollo.json aún no generado (make eval)")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    for key in ("ndcg_at_10", "recall_at_10", "mrr_at_10", "latency_p50_ms", "latency_p95_ms"):
        assert isinstance(metrics[key], (int, float)), key
    for key in ("ndcg_at_10", "recall_at_10", "mrr_at_10"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["latency_p50_ms"] <= metrics["latency_p95_ms"]
