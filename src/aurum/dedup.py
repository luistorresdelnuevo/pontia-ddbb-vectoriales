"""Control de altas: Qdrant genera candidatos y una regla calibrada en desarrollo decide.

Regla, evaluada sobre los k candidatos que devuelve Qdrant (no solo el top-1):
    un candidato "pasa" <=> score >= tau  AND  similitud_léxica(título) >= lam
    duplicado <=> algún candidato pasa; el producto señalado es el que pasa con mayor
    similitud léxica (empate -> mayor score).
- score: coseno nativo de Qdrant entre la nueva ficha (codificada como documento) y el candidato.
- similitud léxica: rapidfuzz token_set_ratio sobre títulos normalizados (robusto a reordenaciones).
Mirar más allá del top-1 resuelve las variantes casi idénticas (misma prenda en otra talla) que el
embedding no separa: el coseno empata y el título decide.
tau y lam se eligen SOLO con altas_desarrollo.csv: máximo F1 y, entre los puntos empatados, el de
mayor margen frente a los casos de desarrollo (barrido + leave-one-out).
"""

from __future__ import annotations

import csv
import json
import logging
import unicodedata
from itertools import product
from typing import Any

import numpy as np
from rapidfuzz import fuzz

from .config import OUTPUT_DIR, ExperimentConfig
from .data import load_incoming, normalize_brand
from .embeddings import Encoder
from .search import DenseSearcher
from .text import build_text, strip_seller_suffix

log = logging.getLogger(__name__)
TAU_GRID = np.round(np.arange(0.80, 1.0001, 0.005), 3)
LAM_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def _norm_title(title: str | None) -> str:
    title = unicodedata.normalize("NFKD", (title or "").lower())
    return "".join(ch for ch in title if not unicodedata.combining(ch))


def prepare_incoming(row: dict[str, Any], config: ExperimentConfig) -> dict[str, Any]:
    row = dict(row)
    if config.dedup.strip_seller_suffix:
        row["title"] = strip_seller_suffix(row.get("title"))
    row["brand_norm"] = normalize_brand(row.get("brand"))
    return row


def candidate_features(config: ExperimentConfig, searcher: DenseSearcher, encoder: Encoder,
                       frame) -> list[dict[str, Any]]:
    rows = [prepare_incoming(r, config) for r in frame.to_dict(orient="records")]
    texts = [build_text(r, config.text_mode) for r in rows]
    # Documento contra documento: la nueva ficha se codifica con el prefijo de pasaje.
    vectors = encoder._encode(texts, config.embedding.doc_prefix)
    feats = []
    for row, vec in zip(rows, vectors):
        hits = searcher.search_vector(vec, config.dedup.candidates)
        title = _norm_title(row["title"])
        candidates = [{
            "product_id": h.product_id,
            "title": h.title,
            "score": round(h.score, 6),
            "lexical": round(fuzz.token_set_ratio(title, _norm_title(h.title)) / 100, 4),
            "brand_match": bool(row["brand_norm"] and normalize_brand(h.brand) == row["brand_norm"]),
        } for h in hits]
        top1 = candidates[0] if candidates else None
        s2 = candidates[1]["score"] if len(candidates) > 1 else 0.0
        feats.append({
            "incoming_id": row["incoming_id"],
            "title": row["title"],
            "candidates": candidates,
            # Rasgos del top-1 (diagnóstico; la decisión usa todos los candidatos)
            "top1_product_id": top1["product_id"] if top1 else None,
            "score": top1["score"] if top1 else 0.0,
            "second_score": s2,
            "margin": round((top1["score"] if top1 else 0.0) - s2, 6),
            "lexical": top1["lexical"] if top1 else 0.0,
            "is_duplicate": row.get("is_duplicate"),
            "reference_product_id": row.get("reference_product_id"),
        })
    return feats


def select(feat: dict[str, Any], tau: float, lam: float) -> dict[str, Any] | None:
    """Candidato señalado como duplicado, o None si ninguno pasa la regla."""
    passing = [c for c in feat["candidates"] if c["score"] >= tau and c["lexical"] >= lam]
    if not passing:
        return None
    return max(passing, key=lambda c: (c["lexical"], c["score"]))


def predict(feat: dict[str, Any], tau: float, lam: float) -> bool:
    return select(feat, tau, lam) is not None


def confusion(feats: list[dict[str, Any]], tau: float, lam: float) -> dict[str, Any]:
    tp = fp = fn = tn = wrong_id = 0
    for f in feats:
        chosen, gold = select(f, tau, lam), bool(f["is_duplicate"])
        if chosen and gold:
            # un positivo solo es correcto si señala el producto de referencia
            if chosen["product_id"] == f["reference_product_id"]:
                tp += 1
            else:
                fp += 1
                fn += 1
                wrong_id += 1
        elif chosen and not gold:
            fp += 1
        elif gold:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "wrong_id": wrong_id,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def decision_margin(feats: list[dict[str, Any]], tau: float, lam: float) -> float:
    """Menor distancia (L-inf, rasgos escalados a [0,1] en desarrollo) de un caso a la frontera.

    Positivo: cuánto puede empeorar el candidato elegido antes de dejar de pasar.
    Negativo: cuánto tendría que mejorar el mejor candidato para pasar.
    """
    cands = [c for f in feats for c in f["candidates"]]
    s_rng = (max(c["score"] for c in cands) - min(c["score"] for c in cands)) or 1.0
    l_rng = (max(c["lexical"] for c in cands) - min(c["lexical"] for c in cands)) or 1.0
    margins = []
    for f in feats:
        gaps = [((c["score"] - tau) / s_rng, (c["lexical"] - lam) / l_rng) for c in f["candidates"]]
        if not gaps:
            continue
        passing = [min(gs, gl) for gs, gl in gaps if gs >= 0 and gl >= 0]
        margins.append(max(passing) if passing else min(max(-gs, -gl) for gs, gl in gaps))
    return min(margins) if margins else 0.0


def fit_rule(feats: list[dict[str, Any]], lam_grid=LAM_GRID) -> tuple[float, float, dict[str, Any]]:
    """Maximiza F1 (empate: más precisión); entre los empatados, el de mayor margen de decisión.

    El margen evita elegir el borde de la región empatada, donde un caso nuevo ligeramente
    distinto a los de desarrollo cambiaría de lado.
    """
    best_key, ties = None, []
    for tau, lam in product(TAU_GRID, lam_grid):
        c = confusion(feats, float(tau), float(lam))
        key = (c["f1"], c["precision"])
        if best_key is None or key > best_key:
            best_key, ties = key, [(float(tau), float(lam))]
        elif key == best_key:
            ties.append((float(tau), float(lam)))
    tau, lam = max(ties, key=lambda tl: (round(decision_margin(feats, *tl), 6), -tl[1], -tl[0]))
    return tau, lam, confusion(feats, tau, lam)


def leave_one_out(feats: list[dict[str, Any]]) -> dict[str, Any]:
    preds = []
    for i in range(len(feats)):
        tau, lam, _ = fit_rule(feats[:i] + feats[i + 1:])
        chosen = select(feats[i], tau, lam)
        preds.append({**feats[i], "loo_tau": tau, "loo_lam": lam,
                      "loo_id": chosen["product_id"] if chosen else None})
    tp = sum(bool(p["is_duplicate"]) and p["loo_id"] == p["reference_product_id"] for p in preds)
    fp = sum(p["loo_id"] is not None and (not p["is_duplicate"] or p["loo_id"] != p["reference_product_id"])
             for p in preds)
    fn = sum(bool(p["is_duplicate"]) and p["loo_id"] != p["reference_product_id"] for p in preds)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "loo_thresholds": [(p["incoming_id"], p["loo_tau"], p["loo_lam"]) for p in preds]}


def _top1_only(feats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**f, "candidates": f["candidates"][:1]} for f in feats]


def _ignore_lexical(feats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Con léxica constante, el elegido es el de mayor score (el top-1)
    return [{**f, "candidates": [{**c, "lexical": 1.0} for c in f["candidates"]]} for f in feats]


def run_dedup(config: ExperimentConfig) -> dict[str, Any]:
    encoder = Encoder(config.embedding)
    searcher = DenseSearcher(config, encoder=encoder)
    searcher.check_ready()

    dev = candidate_features(config, searcher, encoder, load_incoming("dev"))
    tau, lam, dev_conf = fit_rule(dev)
    loo = leave_one_out(dev)
    # Ablaciones (solo desarrollo): qué aporta cada pieza de la regla
    score_only = fit_rule(_ignore_lexical(dev), lam_grid=[0.0])
    top1_only = fit_rule(_top1_only(dev))
    for f in dev:
        chosen = select(f, tau, lam)
        f["predicted_duplicate"] = chosen is not None
        f["matched_product_id"] = chosen["product_id"] if chosen else None
        f["error_type"] = (
            "FP" if chosen and not f["is_duplicate"] else
            "FN" if f["is_duplicate"] and not chosen else
            "WRONG_ID" if chosen and chosen["product_id"] != f["reference_product_id"] else ""
        )

    # Evaluación ciega: misma regla, sin reajustar nada
    evaluation = candidate_features(config, searcher, encoder, load_incoming("eval"))
    eval_rows = []
    for f in evaluation:
        chosen = select(f, tau, lam)
        eval_rows.append({"incoming_id": f["incoming_id"], "predicted_duplicate": str(chosen is not None).lower(),
                          "matched_product_id": chosen["product_id"] if chosen else "",
                          "score": chosen["score"] if chosen else f["score"]})
    with (OUTPUT_DIR / "resultados_duplicados.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["incoming_id", "predicted_duplicate", "matched_product_id", "score"])
        writer.writeheader()
        writer.writerows(eval_rows)
    report = {
        "rule": ("candidato pasa <=> score >= tau AND lexical_title >= lam (sobre top-k de Qdrant); "
                 "duplicado <=> algún candidato pasa; señalado = el que pasa con mayor léxica"),
        "tau": tau, "lam": lam, "candidates_k": config.dedup.candidates,
        "selection": "max F1 (desempate: precisión) y, entre empatados, máximo margen de decisión",
        "decision_margin": round(decision_margin(dev, tau, lam), 4),
        "score_kind": "cosine_similarity (Qdrant, vectores normalizados)",
        "csv_score": "score del candidato señalado; si no hay positivo, score del top-1",
        "dev_confusion": dev_conf,
        "dev_score_only_ablation": {"tau": score_only[0], **score_only[2]},
        "dev_top1_only_ablation": {"tau": top1_only[0], "lam": top1_only[1], **top1_only[2]},
        "dev_leave_one_out": loo,
        "dev_cases": dev,
        "eval_predicted_positive": sum(r["predicted_duplicate"] == "true" for r in eval_rows),
        "eval_cases_features": [{k: f[k] for k in ("incoming_id", "top1_product_id", "score", "margin", "lexical")}
                                for f in evaluation],
        "collection": config.collection,
    }
    (OUTPUT_DIR / "duplicados_desarrollo.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return {k: report[k] for k in ("rule", "tau", "lam", "decision_margin", "dev_confusion",
                                   "dev_score_only_ablation", "dev_top1_only_ablation",
                                   "eval_predicted_positive")} | {"dev_loo": {k: loo[k] for k in
                                                                              ("precision", "recall", "f1")}}
