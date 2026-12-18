"""Métricas de ranking. Contrato fijo para todos los experimentos (ver la sección 1 del informe).

- nDCG@10: ganancia lineal = relevancia graduada (E=3, S=2, C=1, I=0); productos no juzgados = 0;
  IDCG con todos los juicios de la consulta.
- Recall@10 y MRR@10: relevante si relevancia >= min_grade (por defecto 2: Exact y Substitute).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def dcg(gains: Sequence[float]) -> float:
    return float(sum(g / math.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    gains = [qrels.get(pid, 0) for pid in ranked[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10, min_grade: int = 2) -> float:
    relevant = {pid for pid, grade in qrels.items() if grade >= min_grade}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10, min_grade: int = 2) -> float:
    for i, pid in enumerate(ranked[:k], start=1):
        if qrels.get(pid, 0) >= min_grade:
            return 1.0 / i
    return 0.0


def overlap_at_k(candidate: Sequence[str], reference: Sequence[str], k: int = 10) -> float:
    """Fidelidad ANN: fracción del top-k del oráculo exacto que también recupera el índice."""
    ref = set(reference[:k])
    return len(ref & set(candidate[:k])) / len(ref) if ref else 1.0


def judged_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Proporción del top-k con juicio. Si es baja, las métricas infraestiman la calidad."""
    return sum(pid in qrels for pid in ranked[:k]) / max(1, min(k, len(ranked)))


def evaluate_rankings(rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]], *,
                      k: int = 10, min_grade: int = 2) -> dict:
    per_query = {}
    for qid, ranked in rankings.items():
        q = qrels.get(qid, {})
        per_query[qid] = {
            "ndcg_at_10": ndcg_at_k(ranked, q, k),
            "recall_at_10": recall_at_k(ranked, q, k, min_grade),
            "mrr_at_10": mrr_at_k(ranked, q, k, min_grade),
            "judged_at_10": judged_at_k(ranked, q, k),
        }
    summary = {
        metric: float(np.mean([v[metric] for v in per_query.values()])) if per_query else 0.0
        for metric in ("ndcg_at_10", "recall_at_10", "mrr_at_10", "judged_at_10")
    }
    return {"summary": summary, "per_query": per_query}


def percentile_ms(samples: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(samples, dtype=float), q)) if samples else float("nan")
