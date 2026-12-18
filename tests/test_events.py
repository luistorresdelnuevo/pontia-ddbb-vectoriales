"""Mutaciones: los 24 eventos reales sobre un mini-catálogo en una colección aurum_test_*.

Se usa el encoder falso y se sustituye load_catalog en aurum.events por un mini-catálogo que
contiene los 16 productos afectados por actualizaciones/bajas más 60 productos de la muestra.
"""

from __future__ import annotations

import pandas as pd
import pytest

import aurum.events as events_mod
from aurum.config import ExperimentConfig
from aurum.data import load_catalog, load_events
from aurum.search import DenseSearcher
from aurum.store import build_payload
from aurum.text import build_text

def test_events_file_contract():
    ev = load_events()
    assert ev["sequence"].tolist() == list(range(1, 25))
    assert (ev["operation"] == "DELETE").sum() == 8
    upserts = ev[ev["operation"] == "UPSERT"]
    assert len(upserts) == 16
    assert (upserts["catalog_version"] == 2).sum() == 8  # actualizaciones
    assert upserts["product_id"].str.startswith("AURUM-NEW-").sum() == 8  # altas


@pytest.fixture(scope="module")
def mini_catalog() -> pd.DataFrame:
    ev = load_events()
    existing = set(ev.loc[~ev["product_id"].str.startswith("AURUM-NEW-"), "product_id"])
    full = load_catalog("full")
    affected = full[full["product_id"].isin(existing)]
    assert len(affected) == 16, "todas las actualizaciones y bajas deben existir antes de los eventos"
    extra = load_catalog("sample")
    extra = extra[~extra["product_id"].isin(existing)].head(60)
    return pd.concat([affected, extra], ignore_index=True)


@pytest.fixture
def mutated(make_store, fake_encoder, mini_catalog, monkeypatch):
    monkeypatch.setattr(events_mod, "load_catalog", lambda kind="full": mini_catalog)
    store = make_store("events", dim=fake_encoder.dimension)
    config = ExperimentConfig(collection=store.collection, text_mode="title_meta")
    records = mini_catalog.to_dict(orient="records")
    texts = [build_text(r, config.text_mode) for r in records]
    payloads = [build_payload(r, text=t, text_mode=config.text_mode, model_id="fake") for r, t in zip(records, texts)]
    store.upsert([r["record_id"] for r in records], fake_encoder.encode_documents(texts), payloads, batch_size=32)
    assert store.count() == len(records)
    searcher = DenseSearcher(config, store=store, encoder=fake_encoder)
    return config, store, searcher


@pytest.mark.qdrant
def test_apply_events_twice_is_idempotent_and_matches_expected(mutated, fake_encoder, mini_catalog):
    config, store, searcher = mutated
    n0 = store.count()

    first = events_mod.apply_events(config, store, fake_encoder)
    hash_1 = store.snapshot_hash()
    second = events_mod.apply_events(config, store, fake_encoder)
    hash_2 = store.snapshot_hash()

    effects = lambda log: {k: sum(r["effect"] == k for r in log) for k in {r["effect"] for r in log}}  # noqa: E731
    assert effects(first) == {"update": 8, "delete": 8, "insert": 8}
    assert effects(second) == {"update": 16, "delete_noop": 8}
    assert hash_1 == hash_2
    assert store.count() == n0 - 8 + 8 == hash_1[1]

    expected = events_mod.expected_state(config)
    assert len(expected) == store.count()
    got = {str(p.id): p.payload for p in store.retrieve(list(expected))}
    for rid, exp in expected.items():
        assert got[rid]["catalog_version"] == exp["catalog_version"]
        assert got[rid]["title"] == exp["title"]


@pytest.mark.qdrant
def test_events_visible_by_id_and_by_search(mutated, fake_encoder, mini_catalog):
    config, store, searcher = mutated
    events_mod.apply_events(config, store, fake_encoder)
    ev = load_events()
    old_titles = dict(zip(mini_catalog["record_id"], mini_catalog["title"]))

    for row in ev.to_dict(orient="records"):
        found = store.retrieve([row["record_id"]])
        # Las bajas no traen título en el CSV: se busca por el título que tenía antes de borrarse.
        title = row["title"] if row["operation"] != "DELETE" else old_titles[row["record_id"]]
        assert title, row["event_id"]
        hits = searcher.search(title, 10)
        ids = [h.product_id for h in hits]
        if row["operation"] == "DELETE":
            assert found == [], row["event_id"]
            assert row["product_id"] not in ids, row["event_id"]
        else:
            assert found and found[0].payload["catalog_version"] == row["catalog_version"], row["event_id"]
            assert found[0].payload["title"] == row["title"]
            assert found[0].payload.get("last_event_id") == row["event_id"]
            assert ids[0] == row["product_id"], (row["event_id"], ids[:3])
            assert hits[0].catalog_version == row["catalog_version"]  # la búsqueda ve la versión nueva

    checks = events_mod.verify_visibility(config, store, fake_encoder, searcher, timeout=5)
    assert len(checks) == 24 and all(c["ok"] for c in checks)


@pytest.mark.qdrant
def test_consistency_probe_leaves_no_canary(mutated, fake_encoder):
    config, store, _ = mutated
    before = store.snapshot_hash()
    result = events_mod.consistency_probe(config, store, fake_encoder)
    assert result["canary_removed"] is True
    assert result["wait_true"]["visible_immediately"] is True
    assert store.snapshot_hash() == before
