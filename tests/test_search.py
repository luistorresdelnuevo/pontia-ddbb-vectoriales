"""Orden determinista de la búsqueda híbrida cuando la fusión RRF produce empates."""

from types import SimpleNamespace

from aurum.search import break_ties


def _p(pid: str, score: float):
    return SimpleNamespace(score=score, payload={"product_id": pid})


def test_break_ties_orders_equal_scores_by_product_id():
    points = [_p("B09", 0.5), _p("B03", 0.3333333), _p("B01", 0.3333334), _p("B07", 0.25)]
    assert [p.payload["product_id"] for p in break_ties(points, 10)] == ["B09", "B01", "B03", "B07"]


def test_break_ties_is_independent_of_input_order_and_cuts_at_top_k():
    points = [_p("A", 1.0), _p("D", 0.2), _p("C", 0.2), _p("B", 0.2), _p("E", 0.1)]
    expected = ["A", "B", "C"]
    assert [p.payload["product_id"] for p in break_ties(points, 3)] == expected
    assert [p.payload["product_id"] for p in break_ties(list(reversed(points)), 3)] == expected
