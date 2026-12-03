import numpy as np

from turnstile.analytics.metrics import TrackingEval


def _walk(n=40):
    a = np.column_stack([np.linspace(0, 10, n), np.zeros(n)])
    b = np.column_stack([np.linspace(0, 10, n), np.full(n, 5.0)])
    return a, b


def test_perfect_tracking_scores_one():
    ev = TrackingEval()
    a, b = _walk()
    for i in range(len(a)):
        ev.update(["p", "q"], np.array([a[i], b[i]]), [1, 2], np.array([a[i], b[i]]))
    m = ev.compute()
    assert m["MOTA"] == 1.0
    assert m["IDF1"] == 1.0
    assert m["ID_switches"] == 0
    assert m["HOTA"] == 1.0
    assert m["DetA"] == 1.0
    assert m["AssA"] == 1.0


def test_id_swap_halves_association_not_detection():
    ev = TrackingEval()
    a, b = _walk()
    n = len(a)
    for i in range(n):
        ids = [1, 2] if i < n // 2 else [3, 4]  # tracker restarts both identities halfway
        ev.update(["p", "q"], np.array([a[i], b[i]]), ids, np.array([a[i], b[i]]))
    m = ev.compute()
    assert m["DetA"] == 1.0
    assert 0.45 < m["AssA"] < 0.55
    assert 0.65 < m["HOTA"] < 0.75  # sqrt(0.5)
    assert m["ID_switches"] == 2


def test_misses_and_false_positives_hit_detection():
    ev = TrackingEval()
    a, _ = _walk()
    for i in range(len(a)):
        if i % 2:
            ev.update(["p"], a[i][None], [], np.zeros((0, 2)))  # missed
        else:
            ev.update(["p"], a[i][None], [1, 9], np.array([a[i], a[i] + [20, 0]]))  # hit + far false positive
    m = ev.compute()
    assert m["MODA"] < 0.1
    assert m["DetA"] < 0.5


def test_localisation_error_lowers_loca_only():
    ev = TrackingEval()
    a, _ = _walk()
    for i in range(len(a)):
        ev.update(["p"], a[i][None], [1], (a[i] + [0.27, 0])[None])
    m = ev.compute()
    assert m["MOTA"] == 1.0
    assert m["IDF1"] == 1.0
    # sim 0.73: matched at the 14 alphas <= 0.70, unmatched at the 5 above (TrackEval counts LocA as 1 there)
    assert abs(m["LocA"] - (14 * 0.73 + 5 * 1.0) / 19) < 0.005
    assert m["HOTA"] < 0.9
