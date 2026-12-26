"""Calibration of the community test, without any GNN. Cells and replicate counts come from configs/calibration.json.
Usage: python experiments/calibration.py <stage> [--timing]
"""
import hashlib, json, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, networkx as nx
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scipy.stats import binom, hypergeom
from algorithms.swap_test import swap_test
from algorithms.splitting import split_edges
from algorithms.identifiability import select_identifiable
from algorithms.multiple_testing import chains_needed
from data import generators as g

def louvain(B, N, seed):
    G = nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from(B.tolist())
    return sorted((c for c in nx.community.louvain_communities(G, seed=seed) if len(c) >= 5), key=len, reverse=True)

def col(N, idx): s = np.zeros(N, bool); s[np.asarray(list(idx), int)] = True; return s

def probe_sets(B, N, rng):
    """Six candidate sets chosen by looking at B (or at random). Used where no community exists."""
    L = louvain(B, N, int(rng.integers(2**31))); d = np.bincount(B.ravel(), minlength=N) + 1e-6 * rng.random(N); o = np.argsort(d); a, b = L[0], L[int(rng.integers(1, len(L)))] if len(L) > 1 else L[0]
    half = list(a)[:len(a) // 2] + rng.choice(N, len(a) - len(a) // 2, False).tolist()
    return dict(louvain_largest=col(N, a), louvain_random=col(N, b), louvain_half=col(N, half), low_degree=col(N, o[:int(.3 * N)]), hubs=col(N, o[-int(.1 * N):]), random=col(N, rng.choice(N, int(.1 * N), False)))

def planted(cell, N, rng):
    """Returns names, sets, eta. Every set with eta > 0 is in the family, so A2 holds exactly."""
    pm = rng.permutation(N); S, e = {}, {}; h = cell.get("eta", 2.)
    def add(n, idx, eta=0.): S[n], e[n] = col(N, idx), eta
    def null_like(t, ov): return np.concatenate([rng.choice(np.where(S[t])[0], int(round(ov * S[t].sum())), False), rng.choice(np.where(~S[t])[0], S[t].sum() - int(round(ov * S[t].sum())), False)])
    kind = cell["design"]
    if kind in ("base", "many"):
        q, om, on = cell["q"], cell["om"], cell["on"]; M = np.zeros((N, q), bool); cov = pm[:q * cell["size"]]; M[cov, np.arange(len(cov)) % q] = True
        for u in rng.choice(cov, int(on * len(cov)), False): M[u, rng.choice(np.where(~M[u])[0], om - 1, False)] = True
        for j in range(q): add(f"true{j}", np.where(M[:, j])[0], h)
        for ov in (.2, .4, .6): add(f"null_overlap{int(100*ov)}", null_like("true0", ov))
        add("null_random", rng.choice(N, cell["size"], False))
    elif kind == "nested":
        add("outer_true", pm[:100], h); add("inner_true", pm[:40], 1.5); add("outer2_true", pm[100:200], h); add("null_inner", rng.choice(pm[100:200], 40, False))
        add("null_superset", np.concatenate([pm[100:200], rng.choice(pm[200:], 60, False)])); add("null_random", rng.choice(N, 100, False))
    elif kind == "high_overlap":
        p = 0
        for ov in (.5, .65, .8):
            s, t = 60, int(round(60 * ov)); add(f"true_vs_null{int(100*ov)}", pm[p:p + s], h); add(f"null_shares{int(100*ov)}", np.r_[pm[p:p + t], pm[p + s:p + 2 * s - t]]); p += 2 * s - t
            add(f"trueA{int(100*ov)}", pm[p:p + s], h); add(f"trueB{int(100*ov)}", np.r_[pm[p:p + t], pm[p + s:p + 2 * s - t]], h); p += 2 * s - t
    elif kind == "sizes":
        p = 0
        for s in (15, 40, 100, 250): add(f"true_size{s}", pm[p:p + s], h); p += s; add(f"null_size{s}", rng.choice(N, s, False))
    elif kind == "two_block": add("block", pm[:N // 2], h); add("complement", pm[N // 2:], 0.)
    return S, e

def analytic(T, S, B, N, mc):
    d = np.bincount(B.ravel(), minlength=N).astype(float); s = S.astype(float); q = s[B[:, 0]] * s[B[:, 1]]; dd = d[B[:, 0]] * d[B[:, 1]]
    w = ((d @ s)**2 - (d * d) @ s) / 2 - dd @ q; W = (d.sum()**2 - (d * d).sum()) / 2 - dd.sum(); n = s.sum(0)
    return binom.sf(T - 1, mc, np.clip(w / W, 0, 1)), hypergeom.sf(T - 1, N * (N - 1) // 2 - len(B), (n * (n - 1) / 2 - q.sum(0)).astype(int), mc)

def run(a):
    cfg, cid, rep = a; cell = cfg["cells"][cid]; t0 = time.time(); rng = np.random.default_rng([cfg["master_seed"], cell["id"], rep]); fam = cell["family"]; eta = None
    if fam in ("real_randomised", "real_labels"):
        z = np.load(ROOT / "data/processed" / f"{cell['dataset']}.npz"); E, N = z["edges"], int(z["N"])
        if fam == "real_randomised": E = g.randomise_degrees_fixed(E, N, rng)
    else:
        N = cell["N"]; th = g.degree_parameters(N, cell["degrees"], rng); S0, eta = planted(cell, N, rng) if fam == "planted" else ({}, {})
        E = g.sparse_config(N, cell["deg"], th, rng) if N > 2000 else g.logit_graph(N, cell["deg"], th, np.stack(list(S0.values()), 1) if S0 else np.zeros((N, 0), bool), list(eta.values()), rng)
        if fam == "triangles": E = g.close_triangles(E, N, cell["closure"], rng)
    B, C = split_edges(E, cfg["eps"], rng)
    if fam == "planted":
        S = dict(S0)
        if cell["design"] in ("base", "many"):
            o = np.argsort(np.bincount(B.ravel(), minlength=N) + 1e-6 * rng.random(N)); S["null_low_degree"], S["null_hubs"] = col(N, o[:cell["size"]]), col(N, o[-cell["size"]:]); eta |= dict(null_low_degree=0., null_hubs=0.)
            if cell.get("omit"): S.pop(cell["omit"])                          # a real community missing from the family
    elif fam == "real_labels":
        ptr, ix = z["Z_indptr"], z["Z_indices"]; Z = np.zeros((N, int(z["K"])), bool); Z[np.repeat(np.arange(N), np.diff(ptr)), ix] = True; S = {f"label{k}": Z[:, k] for k in range(Z.shape[1]) if Z[:, k].sum() >= 3}
    else: S = probe_sets(B, N, rng)
    names = list(S); M = np.stack([S[n] for n in names], 1); keep, alias, frac = select_identifiable(M, B, cfg["tau"]); F = M[:, keep]
    R = max(cell.get("R_min", 0), chains_needed(len(keep), cfg["alpha"])); o = swap_test(C, B, F, R, int(rng.integers(2**31)), cfg["L_mult"]); pb, ph = analytic(o["T"], F, B, N, len(C))
    return dict(cell=cid, rep=rep, N=N, edges=len(E), hidden=len(C), R=R, L=o["L"], seconds=round(time.time() - t0, 3), names=[names[k] for k in keep], size=F.sum(0).tolist(),
                eta=[eta.get(names[k], 0.) for k in keep] if eta is not None else None, p=o["p"].tolist(), T=o["T"].tolist(), p_binomial=pb.tolist(), p_hypergeometric=ph.tolist(), testable=o["testable"].tolist(),
                acceptance=o["acceptance"].round(4).tolist(), residual_fraction=[round(float(frac[k]), 4) for k in keep], dropped={names[k]: names[v] if v >= 0 else None for k, v in alias.items()})

def code_hash():
    h = hashlib.sha256()
    for f in sorted([*ROOT.glob("algorithms/*.py"), ROOT / "data/generators.py", ROOT / "experiments/calibration.py"]): h.update(f.read_bytes())
    return h.hexdigest()[:16]

if __name__ == "__main__":
    raw = (ROOT / "configs/calibration.json").read_bytes(); cfg = json.loads(raw); stage = sys.argv[1]; timing = "--timing" in sys.argv; ids = [c for c, v in cfg["cells"].items() if v["stage"] == stage]
    if timing: cfg["master_seed"] += 10**6                                   # separate seeds; only times are printed
    jobs = [(cfg, c, r) for c in ids for r in range(2 if timing else cfg["cells"][c]["reps"])]; jobs.sort(key=lambda j: j[2])
    out = ROOT / "results/calibration"; out.mkdir(parents=True, exist_ok=True); tag = dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()); t = time.time(); sec = {}
    with ProcessPoolExecutor(cfg["workers"]) as ex, open(out / ("timing.tmp" if timing else f"{stage}.jsonl"), "w") as f:
        for q in as_completed([ex.submit(run, j) for j in jobs]):
            r = q.result(); sec.setdefault(r["cell"], []).append(r["seconds"])
            if not timing: f.write(json.dumps(r | tag) + "\n")
    print(stage, "wall", round(time.time() - t), tag, "| est. minutes" if timing else "", {c: round(np.median(s) * cfg["cells"][c]["reps"] / cfg["workers"] / 60, 1) for c, s in sec.items()})
