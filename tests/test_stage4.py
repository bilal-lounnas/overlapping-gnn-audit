"""Checks listed in docs/19_stage4_protocol.md, section 9."""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/stage3"))
from experiments.stage4 import single_communities as sc, rules as ru, analyse_single_communities as an
from experiments.stage4.design_check import degrees_only
CFG = json.loads((ROOT / "configs/stage4.json").read_text())


def test_types_match_simulation():
    """Exact excess against graphs drawn from the model, and against graphs drawn from the degree-only model."""
    _, T, _, P, *_ = sc.graph(CFG, "main", 904); Q = degrees_only(P); r = np.random.default_rng(0); S = np.c_[T[:, 5], r.random(1000) < .3].astype(float); assert np.allclose(P, P.T) and np.allclose(P.sum(1), Q.sum(1), atol=2e-3)
    iu = np.triu_indices(1000, 1); s = np.stack([S[iu[0], k] * S[iu[1], k] for k in (0, 1)]).astype(np.float32)
    def mean(M): p = M[iu]; return np.mean([s @ (r.random(len(p)) < p).astype(np.float32) for _ in range(60)], 0)
    ex = np.einsum("ik,ik->k", S, P @ S) / np.einsum("ik,ik->k", S, Q @ S); sim = mean(P) / mean(Q); print(ex, sim); assert np.abs(sim / ex - 1).max() < .06 and ex[0] > 2 and abs(ex[1] - 1) < .1


def test_T_same_as_stage3():
    import warning_signs as ws; from algorithms.multiple_testing import step_up
    _, T, _, _, B, C, *_ = sc.graph(CFG, "main", 905); S = np.c_[T, np.random.default_rng(5).random((1000, 6)) < .1]; a = ws.full_test(S, B, C, 1000, CFG, 7); p = [x for x in sc.test_p(S, B, C, 1000, CFG, 7) if x is not None]; assert p == a["p"] and step_up(np.array(p), .05).sum() == a["certified"] > 0


def test_poisson_known_case():
    from scipy.stats import poisson
    C = np.array([[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5]]); S = np.zeros((6, 1), bool); S[:3] = True; lam = (36 - 12) / 24; assert abs(ru.poisson_tail(S, C, 6)[0] - poisson.sf(2, lam)) < 1e-12


def test_leave_one_out_gain():
    from evaluation.signals import heldout_gain
    _, T, _, _, B, C, *_ = sc.graph(CFG, "main", 905); S = np.c_[T[:, [2, 5]], np.random.default_rng(1).random(1000) < .1]; g = ru.leave_one_out_gain(S, B, C, 1000, .2)
    full = heldout_gain(S, B, C, 1000, .2); ref = [full - heldout_gain(np.delete(S, k, 1), B, C, 1000, .2) for k in range(3)]; print(g, ref); assert np.abs(g - ref).max() < 2e-4 and min(g[:2]) > 5 * abs(g[2])


def test_qs_against_kernel_density():
    from scipy.stats import gaussian_kde
    r = np.random.default_rng(2); v0 = r.gamma(4, 50, 300); q0 = .001 * v0 + r.normal(0, .05, 300); k = gaussian_kde(np.stack([q0, v0])); g = np.linspace(-1.5, 2.5, 20001)
    for q, v in ((.2, 200.), (.35, 200.), (.3, 350.)): d = k(np.stack([g, np.full_like(g, v)])); assert abs(d[g >= q].sum() / d.sum() - ru.qs_p(np.array([q]), np.array([v]), q0, v0)[0]) < 1e-3


def test_analysis_rules():
    assert an.cutoff(range(50), .05) == 47                                        # exactly two of fifty values lie above
    o = lambda f, d, l: dict(fdr_upper=f, diff=d, diff_lower=l); T = dict(fdr_upper=.05); f = lambda O, T=T: an.outcome(T, O, CFG)[0]
    assert f(dict(R3=o(.05, .04, 0), R6=o(.05, .2, .1))) == "C" and f(dict(R3=o(.05, .2, .1), R6=o(.05, .01, -.1))) == "B" and f(dict(R3=o(.05, .2, .1), R1=o(.3, -.5, -1))) == "A" and f(dict(R3=o(.05, .06, -.01))) == "D" and f(dict(R3=o(.05, .2, .1)), dict(fdr_upper=.2)) == "C" and f(dict(R9=o(.01, -.3, -.4), R3=o(.05, .2, .1))) == "A"
    x = dict(size=[30, 40, 50, 60], excess=[2., 1.01, 1.5, 1.], f1=[[.8, 0], [0, 0], [.3, .1], [.1, 0]], T=[.0001, .0002, .0001, None]); v = an.per_graph("T", x, {}, CFG); assert (v["fdr"], v["recovery"], v["mid_accepted"], v["accepted"], v["empty"]) == (.5, .5, 1, 3, 2)


def test_stop_and_restart(tmp_path):
    cfg = CFG | dict(workers=3, copies=2); tag = dict(config_hash="x", code_version="y"); keys = [("rules", "main", 905, "ucode"), ("qs", "main", 905, "ucode"), ("rules", "tune", 905, "ucode")]; a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    sc.execute(cfg, keys, a, tag); sc.execute(cfg, keys[:1], b, tag)
    with open(b, "a") as f: f.write('{"part": "qs", "se')
    sc.execute(cfg, keys, b, tag); rd = lambda p: sorted(json.dumps({k: v for k, v in json.loads(l).items() if k not in ("ticks", "seconds")}) for l in open(p)); assert rd(a) == rd(b) and len(rd(a)) == 3
    r = [json.loads(l) for l in open(a)]; m = [q for q in r if q["set"] == "main"]; assert m[0]["cover_hash"] == m[1]["cover_hash"] and m[0]["graph_hash"] == m[1]["graph_hash"] and all(f == [0.] * 6 for q in r if q["set"] == "tune" for f in q["all"]["f1"])


def test_no_communities_at_all():
    """A detector or OSLOM may report nothing: every rule and the analysis must accept that."""
    from algorithms.identifiability import lift
    E, T, _, P, B, C, *_ = sc.graph(CFG, "main", 906); Z = np.zeros((1000, 0), bool); r = np.random.default_rng(0); assert sc.test_p(Z, B, C, 1000, CFG, 1) == [] and len(lift(Z, B, 1000)) == len(ru.poisson_tail(Z, C, 1000)) == 0 and sc.oslom_hint(E, Z, 1).shape[1] == 0
    assert len(ru.qs_p(*ru.quality_size(Z, E, 1000), r.random(50), r.random(50))) == 0 and ru.f1(Z, T).shape == (0, 6) and len(ru.f1(Z, T[:, :3]).max(1)) == 0
    x = dict(size=[], excess=[], f1=[], T=[], R1=[]); cut = dict(R1=0.)
    for k in ("T", "R1", "R7"): v = an.per_graph(k, x, cut, CFG); assert v["fdr"] == v["recovery"] == v["accepted"] == 0
    assert len(ru.leave_one_out_gain(Z, B, C, 1000, .2)) == 0
