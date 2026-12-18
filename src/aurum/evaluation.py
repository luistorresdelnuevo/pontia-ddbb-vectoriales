"""Experimentos, fidelidad ANN, latencia y artefactos de búsqueda."""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import OUTPUT_DIR, ExperimentConfig
from .data import load_dev_queries, load_eval_queries, load_filtered_queries, load_qrels
from .embeddings import Encoder
from .lexical import BM25Retriever
from .metrics import evaluate_rankings, overlap_at_k, percentile_ms
from .pipeline import build_corpus, embed_corpus, ingest
from .search import DenseSearcher
from .store import QdrantStore, build_payload

log = logging.getLogger(__name__)
K = 10


def environment() -> dict[str, Any]:
    import qdrant_client
    import sentence_transformers

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "qdrant_client": qdrant_client.__version__ if hasattr(qdrant_client, "__version__") else "1.18",
        "sentence_transformers": sentence_transformers.__version__,
    }
    try:
        import urllib.request

        url = os.getenv("QDRANT_URL", "http://localhost:6333")
        info["qdrant_server"] = json.loads(urllib.request.urlopen(url, timeout=3).read())["version"]
    except Exception:  # noqa: BLE001 - solo informativo
        info["qdrant_server"] = "desconocido"
    return info


def _write_run(run_id: str, config: ExperimentConfig, metrics: dict, retrieved: list[dict]) -> Path:
    out = OUTPUT_DIR / "experiments" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config.as_dict(), allow_unicode=True, sort_keys=False))
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    with (out / "retrieved_ids.jsonl").open("w", encoding="utf-8") as fh:
        for row in retrieved:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def measure_latency(searcher: DenseSearcher, queries: list[str], *, warmup: int = 10,
                    repeats: int = 20, seed: int = 7) -> dict[str, Any]:
    """Latencia de esta ejecución: calentamiento, repeticiones y orden aleatorio fijado por semilla."""
    rng = random.Random(seed)
    for i in range(warmup):
        searcher.search(queries[i % len(queries)])
    samples: dict[str, list[float]] = {"encode_ms": [], "search_ms": [], "total_ms": []}
    order = [q for q in queries for _ in range(repeats)]
    rng.shuffle(order)
    for q in order:
        searcher.search(q)
        for key in samples:
            samples[key].append(searcher.last_timing[key])
    result = {
        f"{key}_{p}": round(percentile_ms(vals, q), 3)
        for key, vals in samples.items() for p, q in (("p50", 50), ("p95", 95))
    }
    result.update(warmup=warmup, repeats=repeats, n_queries=len(queries), n_samples=len(order), seed=seed)
    return result


# --------------------------------------------------------------------------- experimentos de desarrollo
def run_experiment(config: ExperimentConfig, *, rebuild: bool = False, latency: bool = True) -> dict:
    dev = load_dev_queries()
    qrels = load_qrels()
    started = time.perf_counter()
    retrieved: list[dict] = []
    extra: dict[str, Any] = {}
    if config.retriever == "bm25":
        corpus = build_corpus(config)
        bm25 = BM25Retriever(corpus.records, corpus.texts)
        rankings = {}
        for row in dev.itertuples(index=False):
            hits = bm25.search(row.query_text, K)
            rankings[row.query_id] = [h.product_id for h in hits]
            retrieved.append({"query_id": row.query_id, "ids": rankings[row.query_id],
                              "scores": [h.score for h in hits]})
        exact_eval = None
    else:
        encoder = Encoder(config.embedding)
        extra["ingest"] = ingest(config, rebuild=rebuild, encoder=encoder)
        searcher = DenseSearcher(config, encoder=encoder)
        rankings, exact_rankings = {}, {}
        for row in dev.itertuples(index=False):
            vec = encoder.encode_query(row.query_text)
            ann = searcher.retrieve(row.query_text, vec, K)
            exact = searcher.retrieve(row.query_text, vec, K, exact=True)
            rankings[row.query_id] = [h.product_id for h in ann]
            exact_rankings[row.query_id] = [h.product_id for h in exact]
            retrieved.append({"query_id": row.query_id, "ids": rankings[row.query_id],
                              "scores": [round(h.score, 6) for h in ann],
                              "exact_ids": exact_rankings[row.query_id]})
        exact_eval = evaluate_rankings(exact_rankings, qrels, k=K, min_grade=config.min_relevant_grade)
        extra["ann_overlap_at_10_vs_exact"] = float(np.mean(
            [overlap_at_k(rankings[q], exact_rankings[q]) for q in rankings]))
        if latency:
            extra["latency"] = measure_latency(searcher, dev["query_text"].tolist())
    evaluation = evaluate_rankings(rankings, qrels, k=K, min_grade=config.min_relevant_grade)
    metrics = {
        "run_id": config.run_id,
        "retriever": config.retriever,
        "model_id": config.embedding.model_id if config.retriever == "dense" else "bm25",
        "hybrid": config.search.hybrid,
        "text_mode": config.text_mode,
        **evaluation["summary"],
        "exact_oracle": exact_eval["summary"] if exact_eval else None,
        "per_query": evaluation["per_query"],
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        **extra,
    }
    out = _write_run(config.run_id, config, metrics, retrieved)
    log.info("Experimento %s -> %s", config.run_id, out)
    return metrics


def summarize_experiments(path: Path | None = None) -> list[dict]:
    rows = []
    for metrics_file in sorted((OUTPUT_DIR / "experiments").glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        if "ndcg_at_10" not in m:
            continue
        lat = m.get("latency") or {}
        rows.append({
            "run_id": m["run_id"], "retriever": "hybrid_rrf" if m.get("hybrid") else m["retriever"], "model_id": m["model_id"],
            "text_mode": m["text_mode"], "ndcg_at_10": round(m["ndcg_at_10"], 4),
            "recall_at_10": round(m["recall_at_10"], 4), "mrr_at_10": round(m["mrr_at_10"], 4),
            "judged_at_10": round(m["judged_at_10"], 3),
            "ann_overlap_vs_exact": m.get("ann_overlap_at_10_vs_exact"),
            "encode_s_catalog": (m.get("ingest") or {}).get("encode_seconds"),
            "search_p50_ms": lat.get("search_ms_p50"), "total_p50_ms": lat.get("total_ms_p50"),
        })
    path = path or OUTPUT_DIR / "tabla_experimentos.csv"
    if rows:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


# --------------------------------------------------------------------------- fidelidad ANN
def fidelity_sweep(config: ExperimentConfig, *, m_values=(4, 8, 16), ef_values=(4, 8, 16, 32, 64, 128, 256),
                   n_probe_queries: int = 200, seed: int = 11) -> dict:
    """Compara el top-10 HNSW con un oráculo exacto (fuerza bruta NumPy) para varios m y hnsw_ef.

    Consultas: las 8 de desarrollo + n títulos aleatorios del catálogo (sin usar etiquetas de evaluación).
    Cada m requiere su propia colección (aurum_exp_fid_m<m>) construida con los mismos vectores cacheados.
    """
    encoder = Encoder(config.embedding)
    corpus = build_corpus(config)
    vectors = embed_corpus(config, corpus, encoder)
    rng = random.Random(seed)
    probe_titles = [corpus.records[i]["title"] for i in rng.sample(range(len(corpus.records)), n_probe_queries)]
    queries = load_dev_queries()["query_text"].tolist() + probe_titles
    qvecs = encoder.encode_queries(queries)
    sims = qvecs @ vectors.T
    oracle = [[corpus.records[j]["product_id"] for j in np.argsort(-row)[:K]] for row in sims]

    filtered = load_filtered_queries()
    fq_vecs = encoder.encode_queries(filtered["query_text"].tolist())
    brands = np.array([r.get("brand") for r in corpus.records], dtype=object)
    f_oracle = []
    for vec, brand in zip(fq_vecs, filtered["filter_value"]):
        idx = np.where(brands == brand)[0]
        order = idx[np.argsort(-(vectors[idx] @ vec))[:K]]
        f_oracle.append([corpus.records[j]["product_id"] for j in order])

    ids = [r["record_id"] for r in corpus.records]
    payloads = [build_payload(r, text=t, text_mode=config.text_mode, model_id=config.embedding.model_id)
                for r, t in zip(corpus.records, corpus.texts)]
    rows = []
    for m in m_values:
        cfg = replace(config, collection=f"aurum_exp_fid_m{m}",
                      index=replace(config.index, hnsw_m=m, ef_construct=max(32, config.index.ef_construct // 2)
                                    if m < 8 else config.index.ef_construct))
        store = QdrantStore(cfg.collection)
        store.ensure_collection(vectors.shape[1], cfg.index)
        if store.count() != len(ids):
            store.upsert(ids, vectors, payloads, batch_size=512)
        state = store.wait_ready(len(ids))
        searcher = DenseSearcher(cfg, store=store, encoder=encoder)
        for ef in ef_values:
            overlaps, f_overlaps, times = [], [], []
            for vec, ref in zip(qvecs, oracle):
                t0 = time.perf_counter()
                hits = searcher.search_vector(vec, K, hnsw_ef=ef)
                times.append((time.perf_counter() - t0) * 1000)
                overlaps.append(overlap_at_k([h.product_id for h in hits], ref))
            for vec, brand, ref in zip(fq_vecs, filtered["filter_value"], f_oracle):
                hits = searcher.search_vector(vec, K, hnsw_ef=ef, brand=brand)
                f_overlaps.append(overlap_at_k([h.product_id for h in hits], ref))
            rows.append({
                "m": m, "ef_construct": cfg.index.ef_construct, "hnsw_ef": ef,
                "recall_at_10_vs_exact": round(float(np.mean(overlaps)), 4),
                "min_recall_at_10": round(float(np.min(overlaps)), 2),
                "filtered_recall_at_10_vs_exact": round(float(np.mean(f_overlaps)), 4),
                "search_p50_ms": round(percentile_ms(times, 50), 3),
                "search_p95_ms": round(percentile_ms(times, 95), 3),
                "indexed_vectors": state["indexed_vectors_count"], "segments": state["segments_count"],
            })
            log.info("fidelidad %s", rows[-1])
    # Comprobación cruzada: el modo exact=True de Qdrant coincide con el oráculo NumPy.
    # Se usa la última colección del barrido (mismos vectores que el oráculo), no la final:
    # esa ya tiene aplicados los eventos y difiere del catálogo original por diseño.
    exact_searcher = DenseSearcher(cfg, store=store, encoder=encoder)
    qdrant_exact_agreement = float(np.mean([
        overlap_at_k([h.product_id for h in exact_searcher.search_vector(v, K, exact=True)], ref)
        for v, ref in zip(qvecs[:50], oracle[:50])
    ]))
    report = {"n_queries": len(queries), "n_filtered_queries": len(filtered), "rows": rows,
              "qdrant_exact_vs_numpy_oracle": qdrant_exact_agreement, "environment": environment()}
    out = OUTPUT_DIR / "fidelidad_ann.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (OUTPUT_DIR / "fidelidad_ann.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


# --------------------------------------------------------------------------- artefactos finales
def final_evaluation(config: ExperimentConfig) -> dict:
    """Genera metricas_desarrollo.json, resultados_busqueda.csv y filtros.json con la config final."""
    encoder = Encoder(config.embedding)
    searcher = DenseSearcher(config, encoder=encoder)
    searcher.check_ready()
    qrels = load_qrels()
    dev = load_dev_queries()

    rankings, exact_rankings = {}, {}
    for row in dev.itertuples(index=False):
        vec = encoder.encode_query(row.query_text)
        rankings[row.query_id] = [h.product_id for h in searcher.retrieve(row.query_text, vec, K)]
        exact_rankings[row.query_id] = [h.product_id for h in searcher.retrieve(row.query_text, vec, K, exact=True)]
    evaluation = evaluate_rankings(rankings, qrels, k=K, min_grade=config.min_relevant_grade)
    latency = measure_latency(searcher, dev["query_text"].tolist())

    # Consultas ciegas -> resultados_busqueda.csv
    eval_q = load_eval_queries()
    search_rows, by_intent = [], {}
    for row in eval_q.itertuples(index=False):
        hits = searcher.search(row.query_text, K)
        ids = [h.product_id for h in hits]
        if len(ids) != K or len(set(ids)) != K:
            raise AssertionError(f"{row.evaluation_id}: se esperaban {K} IDs únicos, hay {len(set(ids))}")
        by_intent.setdefault(row.evaluation_id.rsplit("-", 1)[0], {})[row.query_type] = ids
        search_rows += [{"evaluation_id": row.evaluation_id, "rank": h.rank, "product_id": h.product_id,
                         "score": round(h.score, 6)} for h in hits]
    with (OUTPUT_DIR / "resultados_busqueda.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["evaluation_id", "rank", "product_id", "score"])
        writer.writeheader()
        writer.writerows(search_rows)
    robustness = {
        intent: {f"{a}~{b}": overlap_at_k(v[a], v[b]) for a, b in (("direct", "context"), ("direct", "semantic"),
                                                                   ("context", "semantic"))}
        for intent, v in by_intent.items()
    }

    # Consultas filtradas: el filtro forma parte de la consulta
    filtered_report = []
    for row in load_filtered_queries().itertuples(index=False):
        vec = encoder.encode_query(row.query_text)
        hits = searcher.retrieve(row.query_text, vec, K, brand=row.filter_value)
        exact = searcher.retrieve(row.query_text, vec, K, brand=row.filter_value, exact=True)
        global_hits = searcher.retrieve(row.query_text, vec, K)
        filtered_report.append({
            "workload_id": row.workload_id, "query_text": row.query_text, "brand": row.filter_value,
            "n_results": len(hits), "all_brand_ok": all(h.brand == row.filter_value for h in hits),
            "recall_at_10_vs_exact_filtered": overlap_at_k([h.product_id for h in hits], [h.product_id for h in exact]),
            "brand_in_global_top10": sum(h.brand == row.filter_value for h in global_hits),
            "results": [h.as_dict() for h in hits],
        })
    (OUTPUT_DIR / "filtros.json").write_text(json.dumps(filtered_report, ensure_ascii=False, indent=2))

    metrics = {
        "ndcg_at_10": round(evaluation["summary"]["ndcg_at_10"], 4),
        "recall_at_10": round(evaluation["summary"]["recall_at_10"], 4),
        "mrr_at_10": round(evaluation["summary"]["mrr_at_10"], 4),
        "latency_p50_ms": latency["total_ms_p50"],
        "latency_p95_ms": latency["total_ms_p95"],
        "latency_detail": latency,
        "relevance_contract": {"ndcg_gain": "lineal E=3,S=2,C=1,I=0; no juzgado=0",
                               "recall_mrr_relevant_labels": ["E", "S"] if config.min_relevant_grade == 2
                               else f"grade>={config.min_relevant_grade}"},
        "judged_at_10": round(evaluation["summary"]["judged_at_10"], 3),
        "ann_overlap_at_10_vs_exact": float(np.mean(
            [overlap_at_k(rankings[q], exact_rankings[q]) for q in rankings])),
        "exact_oracle": evaluate_rankings(exact_rankings, qrels, k=K,
                                          min_grade=config.min_relevant_grade)["summary"],
        "per_query": evaluation["per_query"],
        "eval_query_robustness_overlap": robustness,
        "filtered_queries_all_brand_ok": all(r["all_brand_ok"] and r["n_results"] > 0 for r in filtered_report),
        "config": config.as_dict(),
        "collection_status": searcher.store.status(),
        "environment": environment(),
    }
    (OUTPUT_DIR / "metricas_desarrollo.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics

