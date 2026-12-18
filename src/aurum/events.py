"""Aplicación idempotente de eventos_catalogo.csv y verificación de visibilidad."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np

from .config import OUTPUT_DIR, ExperimentConfig
from .data import load_catalog, load_events, record_id_for
from .embeddings import Encoder
from .pipeline import sparse_vectors
from .search import DenseSearcher
from .store import QdrantStore, build_payload, wait_until
from .text import build_text

log = logging.getLogger(__name__)
CANARY_PRODUCT_ID = "AURUM-CANARY-CONSISTENCY"


def expected_state(config: ExperimentConfig) -> dict[str, dict[str, Any]]:
    """Estado esperado tras los eventos, calculado sin tocar Qdrant: record_id -> {version, title}."""
    state = {
        r["record_id"]: {"catalog_version": r["catalog_version"], "title": r["title"]}
        for r in load_catalog(config.catalog).to_dict(orient="records") if r["active"]
    }
    for ev in load_events().to_dict(orient="records"):
        if ev["operation"] == "DELETE" or not ev["active"]:
            state.pop(ev["record_id"], None)
        else:
            state[ev["record_id"]] = {"catalog_version": ev["catalog_version"], "title": ev["title"]}
    return state


def apply_events(config: ExperimentConfig, store: QdrantStore, encoder: Encoder) -> list[dict[str, Any]]:
    """Aplica los eventos en orden de `sequence`. UPSERT re-codifica el texto; DELETE borra el punto.

    Es idempotente: upsert con ID determinista reemplaza; borrar un ID ausente no falla.
    Un UPSERT con active=False se trata como baja (el producto deja de ser consultable).
    """
    events = load_events()
    for ev in events.itertuples(index=False):
        if ev.record_id != record_id_for(ev.product_id):
            raise ValueError(f"{ev.event_id}: record_id no coincide con UUIDv5(product_id)")
    upserts = events[(events["operation"] == "UPSERT") & events["active"]]
    texts = {r["event_id"]: build_text(r, config.text_mode) for r in upserts.to_dict(orient="records")}
    vectors = dict(zip(texts, encoder._encode(list(texts.values()), config.embedding.doc_prefix))) if texts else {}

    log_rows = []
    for ev in events.to_dict(orient="records"):
        existed = bool(store.retrieve([ev["record_id"]]))
        started = time.perf_counter()
        if ev["operation"] == "UPSERT" and ev["active"]:
            payload = build_payload(ev, text=texts[ev["event_id"]], text_mode=config.text_mode,
                                    model_id=config.embedding.model_id)
            payload["last_event_id"] = ev["event_id"]
            store.upsert([ev["record_id"]], np.asarray([vectors[ev["event_id"]]]), [payload], wait=True,
                         sparse=sparse_vectors(config, [texts[ev["event_id"]]]))
            kind = "update" if existed else "insert"
        elif ev["operation"] in {"DELETE", "UPSERT"}:
            store.delete_ids([ev["record_id"]], wait=True)
            kind = "delete" if existed else "delete_noop"
        else:
            raise ValueError(f"Operación desconocida en {ev['event_id']}: {ev['operation']}")
        log_rows.append({"sequence": ev["sequence"], "event_id": ev["event_id"], "operation": ev["operation"],
                         "effect": kind, "product_id": ev["product_id"],
                         "write_ms": round((time.perf_counter() - started) * 1000, 2)})
    return log_rows


def verify_visibility(config: ExperimentConfig, store: QdrantStore, encoder: Encoder,
                      searcher: DenseSearcher, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Comprueba cada evento por las dos rutas de lectura: lectura por ID y búsqueda vectorial."""
    checks = []
    # Las bajas no traen título: se busca con el título que tenía el producto antes de borrarse.
    previous_titles = load_catalog(config.catalog).set_index("record_id")["title"].to_dict()
    for ev in load_events().to_dict(orient="records"):
        rid, pid = ev["record_id"], ev["product_id"]
        probe_title = ev["title"] or previous_titles.get(ev["record_id"])
        if not probe_title:
            raise ValueError(f"{ev['event_id']}: no hay título para comprobar la visibilidad por búsqueda")
        query_vec = encoder.encode_query(probe_title)
        alive = ev["operation"] == "UPSERT" and ev["active"]

        def by_id():
            found = store.retrieve([rid])
            return found[0].payload if found else None

        def by_search():
            return [h.product_id for h in searcher.search_vector(query_vec, 10)]

        if alive:
            payload, id_s, id_n = wait_until(
                by_id, lambda p: p is not None and p.get("catalog_version") == ev["catalog_version"]
                and p.get("title") == ev["title"], timeout=timeout, what=f"{pid} por ID")
            hits, s_s, s_n = wait_until(by_search, lambda h: pid in h, timeout=timeout,
                                        what=f"{pid} en búsqueda")
            ok = True
            rank = hits.index(pid) + 1
        else:
            payload, id_s, id_n = wait_until(by_id, lambda p: p is None, timeout=timeout, what=f"baja {pid}")
            hits, s_s, s_n = wait_until(by_search, lambda h: pid not in h, timeout=timeout,
                                        what=f"baja {pid} fuera de búsqueda")
            ok, rank = True, None
        checks.append({
            "event_id": ev["event_id"], "operation": ev["operation"], "product_id": pid,
            "expected": "visible_v%d" % ev["catalog_version"] if alive else "ausente",
            "ok": ok, "probe_title": probe_title, "rank_in_search_by_title": rank,
            "id_visible_s": round(id_s, 4), "id_attempts": id_n,
            "search_visible_s": round(s_s, 4), "search_attempts": s_n,
        })
    return checks


def consistency_probe(config: ExperimentConfig, store: QdrantStore, encoder: Encoder) -> dict[str, Any]:
    """Escritura con wait=False y lectura inmediata: muestra la ventana entre confirmación y visibilidad.

    Usa un registro canario propio y lo elimina al final (wait=True), así no altera el estado evaluado.
    """
    rid = record_id_for(CANARY_PRODUCT_ID)
    row = {"record_id": rid, "product_id": CANARY_PRODUCT_ID, "title": "Registro canario de consistencia",
           "brand": None, "color": None, "locale": "es", "catalog_version": 1, "active": True, "text": None}
    vec = encoder._encode([row["title"]], config.embedding.doc_prefix)
    payload = build_payload(row, text=row["title"], text_mode=config.text_mode, model_id=config.embedding.model_id)
    results = {}
    for wait in (False, True):
        store.delete_ids([rid], wait=True)
        t0 = time.perf_counter()
        store.upsert([rid], vec, [payload], wait=wait)
        immediate = bool(store.retrieve([rid]))
        _, seconds, attempts = wait_until(lambda: bool(store.retrieve([rid])), bool, timeout=30, interval=0.005,
                                          what="canario visible")
        results[f"wait_{str(wait).lower()}"] = {
            "visible_immediately": immediate, "visible_after_s": round(seconds, 4), "attempts": attempts,
            "call_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    store.delete_ids([rid], wait=True)
    results["canary_removed"] = not store.retrieve([rid])
    results["batch"] = _batch_consistency_probe(store, dim=vec.shape[1])
    return results


def _batch_consistency_probe(store: QdrantStore, *, dim: int, n: int = 3000, seed: int = 5) -> dict[str, Any]:
    """Lote grande con wait=False: la llamada vuelve antes de aplicarse y el recuento crece después.

    Los puntos canario se marcan con brand=AURUM-CANARY y se borran por filtro (wait=True) al terminar.
    """
    from qdrant_client import models

    canary_filter = models.Filter(must=[models.FieldCondition(key="brand", match=models.MatchValue(value="AURUM-CANARY"))])

    def visible() -> int:
        return int(store.client.count(store.collection, count_filter=canary_filter, exact=True).count)

    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [record_id_for(f"AURUM-CANARY-{i}") for i in range(n)]
    payloads = [{"product_id": f"AURUM-CANARY-{i}", "brand": "AURUM-CANARY", "active": True, "catalog_version": 1}
                for i in range(n)]
    points = [models.PointStruct(id=i, vector={"dense": v.tolist()}, payload=p) for i, v, p in zip(ids, vecs, payloads)]
    t0 = time.perf_counter()
    store.client.upsert(store.collection, points=points, wait=False)
    ack_ms = (time.perf_counter() - t0) * 1000
    immediate = visible()
    _, seconds, attempts = wait_until(visible, lambda c: c == n, timeout=60, interval=0.002, what="lote canario")
    store.client.delete(store.collection, points_selector=models.FilterSelector(filter=canary_filter), wait=True)
    return {"n_points": n, "ack_ms": round(ack_ms, 2), "visible_right_after_ack": immediate,
            "all_visible_after_s": round(seconds, 4), "attempts": attempts, "remaining_after_cleanup": visible()}


def apply_events_with_report(config: ExperimentConfig) -> dict[str, Any]:
    encoder = Encoder(config.embedding)
    searcher = DenseSearcher(config, encoder=encoder)
    searcher.check_ready()
    store = searcher.store
    expected = expected_state(config)

    count_before = store.count()
    first = apply_events(config, store, encoder)
    hash_1, n_1 = store.snapshot_hash()
    second = apply_events(config, store, encoder)  # segunda pasada: debe ser un no-op de estado
    hash_2, n_2 = store.snapshot_hash()
    state = store.wait_ready(len(expected))

    # El estado de Qdrant coincide exactamente con el esperado (IDs, versión y título)
    mismatches = []
    ids = list(expected)
    for start in range(0, len(ids), 1000):
        chunk = ids[start:start + 1000]
        got = {str(p.id): p.payload for p in store.retrieve(chunk)}
        for rid in chunk:
            p = got.get(rid)
            if p is None or p["catalog_version"] != expected[rid]["catalog_version"] or p["title"] != expected[rid]["title"]:
                mismatches.append(rid)
    checks = verify_visibility(config, store, encoder, searcher)
    report = {
        "count_before": count_before,
        "count_after_first_pass": n_1,
        "count_after_second_pass": n_2,
        "expected_count": len(expected),
        "snapshot_hash_first": hash_1,
        "snapshot_hash_second": hash_2,
        "idempotent": hash_1 == hash_2 and n_1 == n_2,
        "state_matches_expected": not mismatches and state["exact_count"] == len(expected),
        "mismatches": mismatches[:20],
        "effects_first_pass": {k: sum(r["effect"] == k for r in first) for k in {r["effect"] for r in first}},
        "effects_second_pass": {k: sum(r["effect"] == k for r in second) for k in {r["effect"] for r in second}},
        "all_visibility_checks_ok": all(c["ok"] for c in checks),
        "visibility_checks": checks,
        "events_log": first,
        "consistency_probe": consistency_probe(config, store, encoder),
        "collection_status": state,
    }
    (OUTPUT_DIR / "eventos_informe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return {k: v for k, v in report.items() if k not in ("visibility_checks", "events_log", "collection_status")}
