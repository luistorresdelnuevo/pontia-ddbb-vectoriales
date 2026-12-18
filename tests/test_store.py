"""Batching, idempotencia, filtros dentro de la consulta, seguridad y errores explícitos."""

from __future__ import annotations

import socket

import numpy as np
import pytest

from aurum.config import ExperimentConfig, IndexConfig, load_config, validate_resource_name
from aurum.search import DenseSearcher
from aurum.store import CollectionNotReadyError, ProviderUnavailableError, QdrantStore, batched

from conftest import DIM, make_payloads, unit_vectors


# ------------------------------------------------------------------ batching (sin servidor)
@pytest.mark.parametrize("n, size", [(1501, 500), (1500, 500), (1, 500), (0, 500), (7, 3)])
def test_batched_no_loss_no_duplicates(n, size):
    items = list(range(n))
    batches = list(batched(items, size))
    assert [x for b in batches for x in b] == items
    assert len(batches) == -(-n // size)
    assert all(len(b) == size for b in batches[:-1])


def test_batched_rejects_non_positive():
    with pytest.raises(ValueError):
        list(batched([1, 2], 0))


class _RecordingClient:
    def __init__(self):
        self.calls: list[list] = []

    def upsert(self, collection_name, points, wait=True):
        self.calls.append(points)


def test_upsert_batches_without_loss_or_duplicates():
    store = QdrantStore("aurum_test_offline")
    store.client = _RecordingClient()
    ids, payloads = make_payloads(1501)
    written = store.upsert(ids, unit_vectors(1501), payloads, batch_size=500)
    sizes = [len(c) for c in store.client.calls]
    sent = [str(p.id) for c in store.client.calls for p in c]
    assert written == 1501
    assert sizes == [500, 500, 500, 1]
    assert sent == ids and len(set(sent)) == 1501


def test_upsert_rejects_misaligned_inputs():
    store = QdrantStore("aurum_test_offline")
    store.client = _RecordingClient()
    ids, payloads = make_payloads(3)
    with pytest.raises(ValueError):
        store.upsert(ids, unit_vectors(2), payloads)


# ------------------------------------------------------------------ seguridad (sin servidor)
@pytest.mark.parametrize("name", ["products", "aurum", "Aurum_products", "test_aurum_x", ""])
def test_resource_name_requires_prefix(name):
    with pytest.raises(ValueError):
        validate_resource_name(name)
    with pytest.raises(ValueError):
        QdrantStore(name)


def test_resource_name_accepts_prefix():
    assert validate_resource_name("aurum_test_x") == "aurum_test_x"


def test_config_rejects_foreign_collection(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("collection: products\n")
    with pytest.raises(ValueError):
        load_config(cfg)


@pytest.mark.parametrize("value", [None, "false", "", "1", "yes"])
def test_drop_requires_explicit_cleanup_flag(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("AURUM_ALLOW_CLEANUP", raising=False)
    else:
        monkeypatch.setenv("AURUM_ALLOW_CLEANUP", value)
    store = QdrantStore("aurum_test_never_dropped")

    class _Boom:
        def delete_collection(self, *_a, **_k):
            raise AssertionError("delete_collection no debe llamarse sin AURUM_ALLOW_CLEANUP=true")

    store.client = _Boom()
    with pytest.raises(PermissionError):
        store.drop()


# ------------------------------------------------------------------ errores de proveedor (sin servidor)
def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ping_on_closed_port_raises_provider_unavailable():
    store = QdrantStore("aurum_test_down", url=f"http://127.0.0.1:{_closed_port()}", timeout=2)
    with pytest.raises(ProviderUnavailableError, match="make up"):
        store.ping()


def test_searcher_on_closed_port_raises_provider_unavailable(fake_encoder):
    store = QdrantStore("aurum_test_down", url=f"http://127.0.0.1:{_closed_port()}", timeout=2)
    searcher = DenseSearcher(ExperimentConfig(collection="aurum_test_down"), store=store, encoder=fake_encoder)
    with pytest.raises(ProviderUnavailableError):
        searcher.search("taladro")


# ------------------------------------------------------------------ con Qdrant (colecciones aurum_test_*)
@pytest.mark.qdrant
def test_upsert_twice_is_idempotent(make_store):
    store = make_store("idem")
    ids, payloads = make_payloads(1501)
    vectors = unit_vectors(1501)
    assert store.upsert(ids, vectors, payloads, batch_size=500) == 1501
    first = store.count()
    hash_1 = store.snapshot_hash()
    store.upsert(ids, vectors, payloads, batch_size=500)
    assert first == store.count() == 1501
    assert store.snapshot_hash() == hash_1
    # La colección ya existente se reutiliza sin recrearse ni perder puntos
    assert store.ensure_collection(DIM, IndexConfig()) is False
    assert store.count() == 1501


@pytest.mark.qdrant
def test_incompatible_dimension_is_rejected(make_store):
    store = make_store("dim")
    with pytest.raises(CollectionNotReadyError, match="rebuild"):
        store.ensure_collection(DIM * 2, IndexConfig())


@pytest.fixture
def branded(make_store, fake_encoder):
    """1000 puntos: 'Common' en casi todos, 'RareBrand' en 6, algunos sin marca."""
    n = 1000
    brands = ["RareBrand" if i % 167 == 0 else (None if i % 10 == 1 else "Common") for i in range(n)]
    ids, payloads = make_payloads(n, brands)
    vectors = unit_vectors(n, seed=1)
    store = make_store("filters")
    store.upsert(ids, vectors, payloads, batch_size=256)
    config = ExperimentConfig(collection=store.collection)
    searcher = DenseSearcher(config, store=store, encoder=fake_encoder)
    return searcher, vectors, np.array(brands, dtype=object), [p["product_id"] for p in payloads]


@pytest.mark.qdrant
@pytest.mark.parametrize("exact", [True, False])
def test_brand_filter_is_part_of_the_query(branded, exact):
    searcher, vectors, brands, pids = branded
    query = unit_vectors(1, seed=99)[0]
    rare = np.where(brands == "RareBrand")[0]
    # Oráculo NumPy: top-10 restringido a la marca
    oracle = [pids[j] for j in rare[np.argsort(-(vectors[rare] @ query))][:10]]
    hits = searcher.search_vector(query, 10, brand="RareBrand", exact=exact, hnsw_ef=256)
    assert [h.product_id for h in hits] == oracle
    assert all(h.brand == "RareBrand" for h in hits)
    # Post-filtrar el top-10 global no recuperaría estos productos: el filtro va dentro de la consulta
    global_ids = {h.product_id for h in searcher.search_vector(query, 10, exact=True)}
    assert len(set(oracle) - global_ids) > 0


@pytest.mark.qdrant
def test_brand_filter_common_brand_and_scores_sorted(branded):
    searcher, *_ = branded
    hits = searcher.search_vector(unit_vectors(1, seed=5)[0], 10, brand="Common")
    assert len(hits) == 10 and all(h.brand == "Common" for h in hits)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.qdrant
@pytest.mark.parametrize("brand", ["MarcaQueNoExiste", "rarebrand", ""])
def test_unknown_brand_returns_empty_list(branded, brand):
    searcher, *_ = branded
    assert searcher.search_vector(unit_vectors(1, seed=3)[0], 10, brand=brand) == []


@pytest.mark.qdrant
def test_search_result_format(branded):
    searcher, *_ = branded
    for k in (1, 5, 10, 25):
        hits = searcher.search("producto de prueba", k)
        assert [h.rank for h in hits] == list(range(1, k + 1))
        assert len({h.product_id for h in hits}) == k
        for h in hits:
            d = h.as_dict()
            assert {"product_id", "record_id", "rank", "title", "brand", "score", "score_kind"} <= set(d)
            assert h.score_kind == "cosine_similarity" and h.higher_is_better
            assert -1.0001 <= h.score <= 1.0001
    assert set(searcher.last_timing) == {"encode_ms", "search_ms", "total_ms"}


@pytest.mark.qdrant
def test_invalid_queries(branded):
    searcher, *_ = branded
    with pytest.raises(ValueError):
        searcher.search("   ")
    with pytest.raises(ValueError):
        searcher.search_vector(unit_vectors(1)[0], -1)


@pytest.mark.qdrant
def test_missing_collection_raises_not_ready(qdrant_available, fake_encoder):
    if not qdrant_available:
        pytest.skip("Qdrant no responde (make up)")
    name = "aurum_test_does_not_exist_9f3c"
    store = QdrantStore(name)
    assert not store.exists()
    searcher = DenseSearcher(ExperimentConfig(collection=name), store=store, encoder=fake_encoder)
    with pytest.raises(CollectionNotReadyError):
        searcher.search_vector(unit_vectors(1)[0], 10)
    with pytest.raises(CollectionNotReadyError):
        searcher.search("taladro")


@pytest.mark.qdrant
def test_empty_collection_raises_not_ready(make_store, fake_encoder):
    store = make_store("empty")
    searcher = DenseSearcher(ExperimentConfig(collection=store.collection), store=store, encoder=fake_encoder)
    with pytest.raises(CollectionNotReadyError, match="vacía"):
        searcher.search("taladro")


@pytest.mark.qdrant
def test_drop_with_cleanup_flag(make_store, monkeypatch):
    store = make_store("drop")
    monkeypatch.setenv("AURUM_ALLOW_CLEANUP", "false")
    with pytest.raises(PermissionError):
        store.drop()
    assert store.exists()
    monkeypatch.setenv("AURUM_ALLOW_CLEANUP", "true")
    store.drop()
    assert not store.exists()


@pytest.mark.qdrant
def test_reingest_check_full_pipeline_is_idempotent(make_store, fake_encoder):
    """Recorrido real de ingesta (muestra de 1.500), tres pasadas y dos tamaños de lote."""
    from aurum.pipeline import reingest_check

    store = make_store("reingest")
    config = ExperimentConfig(catalog="sample", collection=store.collection, ingest_batch_size=256)
    report = reingest_check(config, collection=store.collection, encoder=fake_encoder)
    assert report["expected"] == 1500
    assert [p["count_after"] for p in report["passes"]] == [1500, 1500, 1500]
    assert [p["count_before"] for p in report["passes"]] == [0, 1500, 1500]
    assert [p["batch_size"] for p in report["passes"]] == [256, 256, 100]
    assert report["idempotent"] is True
