"""Regla de duplicados: selección entre candidatos y calibración (sin Qdrant ni modelo)."""

from aurum.dedup import confusion, fit_rule, select


def _case(cid, gold, ref, cands):
    return {"incoming_id": cid, "is_duplicate": gold, "reference_product_id": ref,
            "candidates": [{"product_id": p, "score": s, "lexical": l} for p, s, l in cands]}


# Variante en otra talla: el coseno empata y el producto correcto es el 2.º candidato
VARIANT = _case("D1", True, "REF", [("XL", 0.9957, 0.969), ("REF", 0.9957, 0.985), ("X", 0.94, 0.6)])
DEV = [
    VARIANT,
    _case("D2", True, "A", [("A", 0.998, 1.0), ("B", 0.99, 0.96)]),
    _case("D3", True, "C", [("C", 0.978, 1.0), ("Z", 0.87, 0.5)]),
    _case("N1", False, None, [("Q", 0.931, 0.923), ("R", 0.908, 0.83)]),
    _case("N2", False, None, [("S", 0.89, 0.63), ("T", 0.88, 0.4)]),
]


def test_select_prefers_lexical_among_passing_candidates():
    assert select(VARIANT, 0.95, 0.5)["product_id"] == "REF"


def test_select_returns_none_when_nothing_passes():
    assert select(DEV[4], 0.95, 0.5) is None


def test_wrong_id_counts_as_fp_and_fn():
    top1_only = [{**f, "candidates": f["candidates"][:1]} for f in DEV]
    c = confusion(top1_only, 0.95, 0.5)
    assert c["wrong_id"] == 1 and c["fp"] == 1 and c["fn"] == 1


def test_fit_rule_is_perfect_and_avoids_the_edge():
    tau, lam, c = fit_rule(DEV)
    assert c["f1"] == 1.0
    assert lam < 0.985  # no se va al borde que exigiría coincidencia léxica total
    assert 0.931 < tau <= 0.978 or lam > 0.923  # deja fuera N1 por algún lado
