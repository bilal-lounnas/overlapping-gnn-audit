"""Step B runner: the same graph and split for every detector, families as specified, alarm definition."""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/stage2"))
import null_graphs as ng
CFG = json.loads((ROOT / "configs/stage2_null.json").read_text())


def test_graphs_are_deterministic_and_shared():
    for fam in ("er", "ht", "rand", "tri", "planted"):
        a, b = ng.graph(CFG, fam, 901), ng.graph(CFG, fam, 901)
        assert ng.h(a[0]) == ng.h(b[0]) and ng.h(a[3]) == ng.h(b[3]) and a[5:] == b[5:]
        assert len(a[3]) + len(a[4]) == len(a[0]) and abs(len(a[4]) / len(a[0]) - .2) < .05
    assert ng.h(ng.graph(CFG, "ht", 7)[3]) == ng.h(ng.graph(CFG, "ht_K50", 7)[3])
    assert ng.graph(CFG, "ht", 7)[1:3] == (1000, None)


def test_family_properties():
    from experiments.triangle_gate import transitivity
    E, N, T, *_ = ng.graph(CFG, "planted", 902); assert T.shape == (1000, 10) and T.sum() == 1300
    for fam in ("er", "ht", "tri"):
        E = ng.graph(CFG, fam, 902)[0]; assert 9 < 2 * len(E) / 1000 < 11
    assert transitivity(ng.graph(CFG, "tri", 902)[0], 1000) > 1.5 * transitivity(ng.graph(CFG, "ht", 902)[0], 1000)
    from data.load import load
    E0, N0, _, _ = load("fb_686"); E = ng.graph(CFG, "rand", 40)[0]          # reps 40-59 come from fb_686
    assert np.array_equal(np.bincount(E.ravel(), minlength=N0), np.bincount(E0.ravel(), minlength=N0)) and ng.h(E) != ng.h(np.sort(E0, 1))


def test_alarm_ignores_whole_graph_and_small_sets(monkeypatch, tmp_path):
    import models.detectors as md
    monkeypatch.setattr(ng, "OUT", tmp_path)
    def fake(name, E, N, K, X=None, seed=0, **kw):
        S = np.zeros((N, 3), bool); S[:, 0] = True; S[:2, 1] = True; S[:600, 2] = True; return S, {}
    monkeypatch.setattr(md, "detect", fake)
    r = ng.run((CFG, "er", 903, "leiden", None)); assert r["alarm"] is False and r["whole_graph"] == 2 and r["alarm_after_test"] is False
