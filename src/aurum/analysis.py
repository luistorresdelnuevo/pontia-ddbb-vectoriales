"""Atribución de errores: evidencia reproducible de dónde nace cada fallo representativo.

Capas (enunciado, sección 5):
- representación: el vecino exacto ya es semánticamente malo (HNSW = exacto, el error es del modelo);
- índice: el oráculo exacto recupera un elemento que el HNSW pierde;
- datos o filtros: el metadato es inconsistente o falta información;
- persistencia o consistencia: el estado leído aún no coincide con la escritura confirmada.

El índice se compara siempre con el modo exact=True de Qdrant sobre la MISMA colección, de modo
que la diferencia solo puede venir del grafo HNSW.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import replace
from typing import Any

import numpy as np

from .config import DATA_DIR, OUTPUT_DIR, ExperimentConfig
from .data import load_dev_queries, normalize_brand
from .embeddings import Encoder
from .pipeline import build_corpus, embed_corpus
from .search import DenseSearcher
from .store import QdrantStore

K = 10
REPRESENTATION_QUERIES = ("38249", "33633")  # peores nDCG@10 en desarrollo con HNSW = exacto
INDEX_QUERY = "Apple iPhone 7 128GB - Oro Rosa - Desbloqueado (Reacondicionado)"
FIDELITY_COLLECTION = "aurum_exp_fid_m16"  # la crea `make fidelity` con los vectores del catálogo original


def _labels() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with (DATA_DIR / "relevancias_desarrollo.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["query_id"], {})[row["product_id"]] = row["esci_label"]
    return out


def _read_json(name: str) -> Any:
    path = OUTPUT_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


def _ids(hits) -> list[str]:
    return [h.product_id for h in hits]


def representation_cases(config, encoder, searcher, corpus, vectors) -> list[dict[str, Any]]:
    labels = _labels()
    dev = load_dev_queries()
    queries = dict(zip(dev["query_id"].astype(str), dev["query_text"]))
    # El caso es de la rama densa (experimento B); el híbrido final se muestra para ver cuánto lo corrige BM25
    dense = (_read_json("experiments/B_e5small_title_meta/metrics.json") or {}).get("per_query", {})
    bm25 = ((_read_json("experiments/A_bm25_title_meta/metrics.json") or {}).get("per_query", {}))
    final = (_read_json("metricas_desarrollo.json") or {})
    final_pq = final.get("per_query", {})
    final_label = "hybrid_rrf" if (final.get("config") or {}).get("search", {}).get("hybrid") else "final"
    pid = [r["product_id"] for r in corpus.records]
    cases = []
    for qid in REPRESENTATION_QUERIES:
        text = queries[qid]
        vec = encoder.encode_query(text)
        ann = searcher.search_vector(vec, K)
        exact = searcher.search_vector(vec, K, exact=True)
        # Posición en el ranking exacto completo de los productos Exact (catálogo original)
        sims = vectors @ vec
        order = np.argsort(-sims)
        rank = {pid[j]: r + 1 for r, j in enumerate(order)}
        exact_labelled = sorted((rank[p], p) for p, lab in labels[qid].items() if lab == "E" and p in rank)
        cases.append({
            "layer": "representación",
            "query_id": qid, "query_text": text,
            "ann_equals_exact": _ids(ann) == _ids(exact),  # en Qdrant, misma colección
            "label_legend": "E/S/C/I = juicio ESCI; '-' = sin juicio (cuenta como 0 en nDCG)",
            "ndcg_at_10_dense": round(dense.get(qid, {}).get("ndcg_at_10", float("nan")), 4),
            "ndcg_at_10_bm25": round(bm25.get(qid, {}).get("ndcg_at_10", float("nan")), 4),
            f"ndcg_at_10_{final_label}": round(final_pq.get(qid, {}).get("ndcg_at_10", float("nan")), 4),
            "judgments": {lab: sum(v == lab for v in labels[qid].values()) for lab in "ESCI"},
            # Top-10 exacto sobre el catálogo original: el mismo estado en que se midió nDCG (antes de eventos)
            "exact_top10_original_catalog": [
                {"rank": r + 1, "score": round(float(sims[j]), 4), "label": labels[qid].get(pid[j], "-"),
                 "title": corpus.records[j]["title"]} for r, j in enumerate(order[:K])],
            "best_exact_labelled_E": [{"rank_exact": r, "score": round(float(sims[pid.index(p)]), 4),
                                       "title": corpus.records[pid.index(p)]["title"]} for r, p in exact_labelled[:3]],
        })
    return cases


def index_case(config, encoder, corpus) -> dict[str, Any]:
    store = QdrantStore(FIDELITY_COLLECTION)
    if not store.exists():
        return {"layer": "índice", "skipped": f"falta {FIDELITY_COLLECTION}: ejecuta `make fidelity`"}
    cfg = replace(config, collection=FIDELITY_COLLECTION)
    searcher = DenseSearcher(cfg, store=store, encoder=encoder)
    vec = encoder.encode_query(INDEX_QUERY)
    exact = searcher.search_vector(vec, K, exact=True)
    by_ef = {}
    for ef in (64, config.search.hnsw_ef):
        hits = searcher.search_vector(vec, K, hnsw_ef=ef)
        by_ef[ef] = {"overlap_at_10": len(set(_ids(hits)) & set(_ids(exact))) / K,
                     "top3": [{"score": round(h.score, 4), "title": h.title} for h in hits[:3]]}

    # Con el ef final: qué pierde el HNSW en las 208 consultas del barrido y cuánto pesa
    rng = random.Random(11)
    probes = [corpus.records[i]["title"] for i in rng.sample(range(len(corpus.records)), 200)]
    queries = load_dev_queries()["query_text"].tolist() + probes
    losses = []
    for q, qv in zip(queries, encoder.encode_queries(queries)):
        ex = searcher.search_vector(qv, K, exact=True)
        got = searcher.search_vector(qv, K)
        lost = [h for h in ex if h.product_id not in set(_ids(got))]
        for h in lost:
            losses.append({"query": q, "rank_exact": h.rank, "score_exact": round(h.score, 4),
                           "gap_to_hnsw_10th": round(h.score - got[-1].score, 4), "title": h.title})
    return {
        "layer": "índice",
        "collection": FIDELITY_COLLECTION, "query_text": INDEX_QUERY,
        "exact_top3": [{"score": round(h.score, 4), "title": h.title} for h in exact[:3]],
        "hnsw_by_ef": by_ef,
        "final_ef": config.search.hnsw_ef,
        "final_ef_losses": {
            "n_queries": len(queries),
            "queries_with_loss": len({x["query"] for x in losses}),
            "lost_items": len(losses),
            "max_gap_to_hnsw_10th": max((x["gap_to_hnsw_10th"] for x in losses), default=0.0),
            "max_score_lost": max((x["score_exact"] for x in losses), default=0.0),
            "examples": sorted(losses, key=lambda x: -x["gap_to_hnsw_10th"])[:5],
        },
    }


def data_case(corpus) -> dict[str, Any]:
    filtros = _read_json("filtros.json") or []
    target = next((f for f in filtros if f["workload_id"] == "FILTER-002"), None)
    flagged = []
    if target:
        name = normalize_brand(target["brand"])
        flagged = [{"rank": i + 1, "brand": r["brand"], "score": round(r["score"], 4), "title": r["title"]}
                   for i, r in enumerate(target["results"]) if name not in normalize_brand(r["title"])]
    # El filtro es igualdad exacta: ¿hay variantes de la marca o productos sin marca que se queden fuera?
    brands = [r.get("brand") for r in corpus.records]
    norm = [normalize_brand(b) if b else None for b in brands]
    consistency = {}
    for f in filtros:
        n = normalize_brand(f["brand"])
        variants = sorted({b for b, x in zip(brands, norm) if x == n})
        consistency[f["brand"]] = {"variants_in_catalog": variants, "count": sum(x == n for x in norm)}
    return {
        "layer": "datos / filtros",
        "workload_id": "FILTER-002", "query_text": target["query_text"] if target else None,
        "brand": target["brand"] if target else None,
        "all_brand_ok": target["all_brand_ok"] if target else None,
        "results_whose_title_lacks_brand": flagged,
        "brand_variants": consistency,
        "catalog_null_brand": sum(b is None for b in brands),
    }


def consistency_case() -> dict[str, Any]:
    report = _read_json("eventos_informe.json") or {}
    probe = report.get("consistency_probe")
    if not probe:
        return {"layer": "persistencia / consistencia", "skipped": "falta eventos_informe.json: ejecuta `make events`"}
    return {
        "layer": "persistencia / consistencia",
        "batch_wait_false": probe["batch"],
        "single_point": {"wait_false": probe["wait_false"], "wait_true": probe["wait_true"]},
        "events_idempotent": report.get("idempotent"),
        "events_state_matches_expected": report.get("state_matches_expected"),
    }


def error_attribution(config: ExperimentConfig) -> dict[str, Any]:
    encoder = Encoder(config.embedding)
    corpus = build_corpus(config)
    vectors = embed_corpus(config, corpus, encoder)
    searcher = DenseSearcher(config, encoder=encoder)
    searcher.check_ready()
    report = {
        "collection": config.collection,
        "cases": [
            *representation_cases(config, encoder, searcher, corpus, vectors),
            index_case(config, encoder, corpus),
            data_case(corpus),
            consistency_case(),
        ],
    }
    (OUTPUT_DIR / "atribucion_errores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
