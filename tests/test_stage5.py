"""Checks listed in docs/21_stage5_protocol.md, section 10."""
import copy, json, pathlib, random, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.stage5 import seed_rule as sr, analyse_seed_rule as an
CFG = json.loads((ROOT / "configs/stage5.json").read_text())


def ratio(e, G, N):
    """Internal edges of all label-shaped groups over the number expected from degrees."""
    d = np.bincount(e.ravel(), minlength=N).astype(float); g = G.astype(float); return (g[e[:, 0]] * g[e[:, 1]]).sum() / (((d @ g) ** 2 - (d * d) @ g) / (2 * d.sum())).sum()


def test_twin_graphs():
    """Degrees kept, no loops or double edges, a tenth of the edges across, and no excess of edges in the shuffled half."""
    for unit in ("fb_348", "fb_1912", "amazon"):
        E0, N, L = sr.original(unit, 900); ex, real, ex1 = [], [], []; d0 = np.bincount(E0.ravel(), minlength=N); G = L[:, (L.sum(0) >= 5) & (L.sum(0) <= N / 4)]
        for rep in range(900, 904) if unit != "amazon" else [900]:
            for part in ("A0", "A1"):
                E, M, LL, n, *_ = sr.graph(CFG, part, unit, rep); s = np.sort(E, 1); assert M == 2 * N and n == N and len(np.unique(s, axis=0)) == len(E) == 2 * len(E0) and (E[:, 0] != E[:, 1]).all() and not LL[N:].any()
                d = np.bincount(E.ravel(), minlength=M); assert (d[:N] == d0).all() and (part == "A1" or (d[N:] == d0).all()); assert abs(((E < N).sum(1) == 1).mean() - .1) < .02
                (ex if part == "A0" else ex1).append(ratio(E[(E >= N).all(1)] - N, G, N)); real.append(ratio(E[(E < N).all(1)], G, N))
        print(unit, "observed over expected: shuffled", np.mean(ex), "shuffled + triangles", np.mean(ex1), "real", np.mean(real)); assert .6 < np.mean(ex) < 1.15 and .6 < np.mean(ex1) < 1.4 and np.mean(real) > 1.5 * np.mean(ex)


def test_stability_by_hand():
    r = np.random.default_rng(0); F = [r.random((40, k)) < .3 for k in (4, 5, 3)]; st = sr.stability(F); sets = [[set(np.where(c)[0]) for c in S.T] for S in F]; f = lambda a, b: 2 * len(a & b) / (len(a) + len(b))
    for i in range(3): assert np.allclose(st[i], [np.mean([max(f(a, b) for b in sets[j]) for j in range(3) if j != i]) for a in sets[i]])
    assert len(sr.stability([F[0][:, :0], F[1], F[2]])[0]) == 0 and np.allclose(sr.stability([F[0], F[1][:, :0], F[1][:, :0]])[0], 0)


def test_rules_same_as_stage4():
    from experiments.stage4 import single_communities as sc, analyse_single_communities as a4; c4 = json.loads((ROOT / "configs/stage4.json").read_text()); _, T, _, _, B, C, *_ = sc.graph(c4, "main", 905)
    S = np.c_[T, np.random.default_rng(5).random((1000, 6)) < .1]; p = sc.test_p(S, B, C, 1000, c4, 7); assert (sr.test_decisions(S, B, C, 1000, CFG, 7) == a4.accept("T", dict(T=p), {}, .05)).all() and any(sr.test_decisions(S, B, C, 1000, CFG, 7))


def test_analysis_by_hand():
    x = dict(size=[10, 10, 30, 30], shuffled=[1., 0., .1, .5], best=[0., .8, .6, .2], match=[[], [0], [0, 2], []], stability=[.9, .8, .6, .75]); c = an.count(x, np.array(x["stability"]) > .7, CFG, [10, 5, 30]); assert (c["fdr"], c["matched"], c["false"], c["real"], c["between"], c["between_all"], c["by_size"]) == (.5, 1, 1, 1, 1, 1, [0, 1, 0, 0])
    base = an.count(x, np.ones(4, bool), CFG, [10, 5, 30]); u = an.pooled([[c]], [[base]]); assert u["retention"] == .5 and u["fdr"] == .5 and base["matched"] == 2
    n = {v: dict(false=20, matched=20) for v in ("A0", "A1")}; g = dict(fdr=.1, retention=.8); assert an.unit_verdict({"A0": g, "A1": g}, n, CFG)[0] == "pass" and an.unit_verdict({"A0": g, "A1": dict(fdr=.11, retention=.7)}, n, CFG) == ("fail", ["A1 error", "A1 retention"]) and an.unit_verdict({"A0": g, "A1": g}, n | {"A1": dict(false=9, matched=20)}, CFG)[0] == "not evaluable"
    f = lambda a, b, c: an.verdict({i: (v, []) for i, v in enumerate(["pass"] * a + ["fail"] * b + ["not evaluable"] * c)}); assert [f(7, 1, 0), f(7, 0, 1), f(6, 2, 0), f(5, 3, 0), f(6, 0, 2)] == ["supported", "supported", "open", "not supported", "open"]
    y = dict(size=[10, 11, 12, 40], best=[.9, .5, .7, .1], stability=[.9, .2, .3, .1]); d = an.matched_difference(y, .7, 1.25); assert abs(d[0] - .3) < 1e-12 and d[1:] == (1, 1)


def test_restart_hashes_and_blind_analysis(tmp_path):
    """Stop and restart; same graphs for all detectors; the full analysis runs on shuffled scores, with some covers emptied."""
    cfg = CFG | dict(workers=3); tag = dict(config_hash="x", code_version="y"); K = [("A1", "fb_698", 900, "ucode"), ("A1", "fb_698", 900, "dsfocd"), ("A1", "fb_698", 900, "oslom"), ("B", "fb_698", 900, "ucode"), ("C", "fb_698", 900, "ucode")]; a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    sr.execute(cfg, K, a, tag); sr.execute(cfg, K[:2], b, tag)
    with open(b, "a") as f: f.write('{"part": "A0", "un')
    sr.execute(cfg, K, b, tag); rd = lambda p: sorted(json.dumps({k: v for k, v in json.loads(l).items() if k not in ("ticks", "seconds")}) for l in open(p)); assert rd(a) == rd(b) and len(rd(a)) == 5
    R = {(r["part"], r["detector"]): r for r in map(json.loads, open(a))}; assert len({r["graph_hash"] for (p, _), r in R.items() if p == "A1"}) == 1 and R["A1", "ucode"]["split_hash"] == R["A1", "dsfocd"]["split_hash"]
    rnd = random.Random(0); X = []; empty = dict(size=[], shuffled=[], best=[], match=[], stability=[], poisson=[], test=[])
    for u, n in CFG["units"].items():
        for rep in range(n):
            for d in [*CFG["detectors"], "oslom"]:
                for p in ("A0", "A1") if d == "oslom" else sr.PARTS:
                    r = copy.deepcopy(R["A1" if p[0] == "A" else p, "oslom" if d == "oslom" else "ucode"]) | dict(part=p, unit=u, rep=rep, detector=d, graph_hash="g", config_hash="x", code_version="y")
                    for x in r.get("runs", []): rnd.shuffle(x["stability"])
                    if rep == 1:
                        for q in ("split", "oslom_hint", "oslom_alone"):
                            if q in r: r[q] = empty
                        if "runs" in r: r["runs"][0] = empty
                    X.append(r)
    p = tmp_path / "blind.jsonl"; p.write_text("\n".join(map(json.dumps, X))); an.main(p)
