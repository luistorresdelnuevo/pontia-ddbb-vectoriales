"""Baseline léxico interpretable: BM25 (Okapi) sobre el mismo texto que el sistema denso."""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .config import SearchResult

SPANISH_STOPWORDS = frozenset(
    "a al algo con como de del el en es esta este la las lo los mas me mi muy no o para pero por "
    "que se sin sobre su sus te tu un una uno unos unas y ya yo quiero busco necesito".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [tok for tok in _TOKEN.findall(text) if tok not in SPANISH_STOPWORDS]


class BM25Retriever:
    score_kind = "bm25"

    def __init__(self, records: Sequence[dict], texts: Sequence[str]):
        if len(records) != len(texts):
            raise ValueError("records y texts deben estar alineados")
        self.records = list(records)
        self.index = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, top_k: int = 10, brand: str | None = None) -> list[SearchResult]:
        scores = self.index.get_scores(tokenize(query))
        if brand is not None:
            mask = np.array([r.get("brand") == brand for r in self.records])
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")[:top_k]
        results = []
        for rank, idx in enumerate(order, start=1):
            if not np.isfinite(scores[idx]):
                break
            rec = self.records[idx]
            results.append(SearchResult(
                product_id=rec["product_id"], record_id=rec["record_id"], rank=rank,
                title=rec["title"], brand=rec.get("brand"), color=rec.get("color"),
                catalog_version=rec.get("catalog_version"), score=float(scores[idx]),
                score_kind=self.score_kind, higher_is_better=True,
            ))
        return results


# --------------------------------------------------------------------------- BM25 como vector sparse en Qdrant
BM25_K1 = 1.2
BM25_B = 0.75


def term_id(token: str) -> int:
    """Índice estable del término en el vector sparse (hash CRC32 de 31 bits)."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def average_doc_length(texts: Sequence[str]) -> float:
    return float(np.mean([len(tokenize(t)) for t in texts])) if texts else 1.0


def bm25_document_sparse(text: str, avgdl: float, k1: float = BM25_K1, b: float = BM25_B) -> tuple[list[int], list[float]]:
    """Parte TF saturada de BM25. Qdrant aporta el IDF con Modifier.IDF en el momento de la consulta."""
    tokens = tokenize(text)
    dl = len(tokens)
    weights: Counter[int] = Counter()
    for tok, tf in Counter(tokens).items():
        weights[term_id(tok)] += tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / max(avgdl, 1e-9)))
    indices = sorted(weights)
    return indices, [float(weights[i]) for i in indices]


def bm25_query_sparse(text: str) -> tuple[list[int], list[float]]:
    indices = sorted({term_id(tok) for tok in tokenize(text)})
    return indices, [1.0] * len(indices)
