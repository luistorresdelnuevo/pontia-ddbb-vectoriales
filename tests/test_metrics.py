"""Métricas de ranking con casos calculados a mano (contrato de relevancia, sección 1 del informe)."""

from __future__ import annotations

import math

import pytest

from aurum.metrics import (dcg, evaluate_rankings, judged_at_k, mrr_at_k, ndcg_at_k, overlap_at_k,
                           percentile_ms, recall_at_k)

QRELS = {"a": 3, "b": 2, "c": 1, "d": 0, "e": 2}
RANKED = ["x", "a", "c", "b"]  # x no juzgado (=0)


def test_dcg_by_hand():
    assert dcg([3, 2, 1]) == pytest.approx(3 / 1 + 2 / math.log2(3) + 1 / 2)


def test_ndcg_by_hand():
    dcg_hand = 0 + 3 / math.log2(3) + 1 / math.log2(4) + 2 / math.log2(5)
    idcg_hand = 3 + 2 / math.log2(3) + 2 / math.log2(4) + 1 / math.log2(5) + 0
    assert ndcg_at_k(RANKED, QRELS) == pytest.approx(dcg_hand / idcg_hand)
    assert ndcg_at_k(RANKED, QRELS) == pytest.approx(0.57165, abs=1e-5)


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k(["a", "b", "e", "c", "d"], QRELS) == pytest.approx(1.0)
    assert ndcg_at_k(["a"], {}) == 0.0
    assert ndcg_at_k([], QRELS) == 0.0


def test_recall_uses_e_and_s_only():
    # relevantes (grado >= 2) = {a, b, e}; en el ranking aparecen a y b; c (complemento) no cuenta
    assert recall_at_k(RANKED, QRELS) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, QRELS, min_grade=3) == pytest.approx(1.0)
    assert recall_at_k(RANKED, {"c": 1}) == 0.0


def test_mrr_by_hand():
    assert mrr_at_k(RANKED, QRELS) == pytest.approx(1 / 2)
    assert mrr_at_k(["c", "x", "e"], QRELS) == pytest.approx(1 / 3)  # c es complemento: no relevante
    assert mrr_at_k(["x", "y"], QRELS) == 0.0


def test_cutoff_at_k():
    ranked = [f"n{i}" for i in range(10)] + ["a"]  # relevante en posición 11
    assert recall_at_k(ranked, QRELS) == 0.0
    assert mrr_at_k(ranked, QRELS) == 0.0
    assert ndcg_at_k(ranked, QRELS) == 0.0


def test_overlap_and_judged():
    assert overlap_at_k(["a", "b", "z"], ["a", "b", "c"], k=3) == pytest.approx(2 / 3)
    assert overlap_at_k(["a"], []) == 1.0
    assert judged_at_k(RANKED, QRELS) == pytest.approx(3 / 4)


def test_evaluate_rankings_means_per_query():
    qrels = {"q1": {"a": 3}, "q2": {"b": 2}}
    out = evaluate_rankings({"q1": ["a"], "q2": ["x", "b"]}, qrels)
    assert out["summary"]["mrr_at_10"] == pytest.approx((1 + 0.5) / 2)
    assert out["summary"]["recall_at_10"] == pytest.approx(1.0)
    assert set(out["per_query"]) == {"q1", "q2"}


def test_percentile():
    assert percentile_ms([1, 2, 3, 4, 5], 50) == 3
    assert math.isnan(percentile_ms([], 95))
