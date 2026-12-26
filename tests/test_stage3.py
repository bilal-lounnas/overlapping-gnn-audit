"""Checks listed in docs/15_stage3_protocol.md, section 8."""
import json, pathlib, sys
import numpy as np, networkx as nx
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/stage3"))
import warning_signs as ws, analyse_warning_signs as an
from evaluation import signals as sg
CFG = json.loads((ROOT / "configs/stage3.json").read_text())


def test_heldout_gain_sign():
    null, true = [], []
    for rep in (903, 907, 911):                                                  # effect 3 (index 3 of the effects)
        E, T, eta, B, C, *_ = ws.graph(CFG, "M1", 1, rep); assert eta == 3.; true.append(sg.heldout_gain(T, B, C, 1000, .2))
        E, _, _, B, C, *_ = ws.graph(CFG, "M1", 0, rep); null.append(sg.heldout_gain(T, B, C, 1000, .2))
    print(null, true); assert np.mean(null) <= 0 and min(true) > 0


def test_modularity_matches_networkx():
    E = ws.graph(CFG, "M1", 0, 904)[0]; lab = np.random.default_rng(0).integers(7, size=1000); G = nx.Graph(); G.add_nodes_from(range(1000)); G.add_edges_from(E.tolist())
    assert abs(sg.modularity(lab[:, None] == np.arange(7), E, 1000) - nx.community.modularity(G, [set(np.where(lab == k)[0].tolist()) for k in range(7)])) < 1e-10


def test_full_chains_same_decisions():
    from algorithms.identifiability import select_identifiable; from algorithms.multiple_testing import chains_needed, harmonic, step_up; from algorithms.swap_test_fast import swap_test_fast
    for rep in (900, 901, 902):
        _, T, _, B, C, *_ = ws.graph(CFG, "M1", 1, rep); S = np.c_[T, np.random.default_rng(rep).random((1000, 6)) < .1]; k = select_identifiable(S, B, .1)[0]; R = chains_needed(len(k), .05)
        p, q = (swap_test_fast(C, B, S[:, k], R, 5, s, 4)["p"] for s in (1., .05 / harmonic(len(k)))); assert (step_up(p, .05) == step_up(q, .05)).all() and (sg.min_adjusted_by(p) <= .05 + 1e-12) == step_up(p, .05).any()


def test_auc_and_verdict():
    from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(1); a, b = r.integers(6, size=40), r.integers(5, size=30); W = sg.auc_matrix(a, b); assert abs(W.mean() - roc_auc_score(np.r_[np.ones(40), np.zeros(30)], np.r_[a, b])) < 1e-12
    eff = np.repeat([1., 2.], 20); c1, c0 = an.resample(eff, 30, 50, r); assert (c1[:, :20].sum(1) == 20).all(); k = 7; assert abs(((c1 @ W) * c0).sum(1)[k] / W.size - sg.auc_matrix(np.repeat(a, c1[k].astype(int)), np.repeat(b, c0[k].astype(int))).mean()) < 1e-12
    e = r.normal(0, .01, 5000); assert an.verdict(np.stack([.2 + e, .2 + e]), .05)[0] == "supported" and an.verdict(np.stack([.2 + e, e]), .05)[0] == "not supported" and an.verdict(np.stack([.2 + e, .06 + 5 * e]), .05)[0] == "open"


def test_resume_gives_same_results(tmp_path):
    cfg = CFG | dict(workers=2, copies=2); tag = dict(config_hash="x", code_version="y"); keys = [("M1", z, 905, "leiden") for z in (0, 1)] + [("M2", 0, 905, "leiden")]; a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    ws.execute(cfg, keys, a, tag); ws.execute(cfg, keys[:1], b, tag)
    with open(b, "a") as f: f.write('{"mix": "M1", "plan')                        # line cut by an interruption
    ws.execute(cfg, keys, b, tag)
    def rd(p): return sorted(json.dumps({k: v for k, v in json.loads(l).items() if k not in ("ticks", "seconds")}) for l in open(p))
    assert rd(a) == rd(b) and len(rd(a)) == 3
