"""Gate 1: the triangle-aware test against the current test, on the same graphs, splits and families. No GNN.
Protocol: docs/08_triangle_test_protocol.md. Cells: configs/triangle_gate.json.
Usage: python experiments/triangle_gate.py [--pilot]
"""
import hashlib, json, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, scipy.sparse as sp
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from algorithms.swap_test_fast import swap_test_fast
from algorithms.triangle_test import triangle_test, randomise_keep_triangles
from algorithms.splitting import split_edges
from algorithms.identifiability import select_identifiable
from algorithms.multiple_testing import chains_needed, harmonic, step_up
from data import generators as g
from experiments.calibration import planted, probe_sets, col

def transitivity(E, N):
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (N, N)).tocsr(); A = A + A.T; d = np.asarray(A.sum(1)).ravel(); return float((A @ A).multiply(A).sum() / max((d * (d - 1)).sum(), 1))

def make(cell, N, rng):
    """Graph, planted sets and effects. closure: share of edges replaced by triangle-closing edges, 'rounds' times."""
    th = g.degree_parameters(N, "cm", rng); S, eta = planted(cell, N, rng) if "design" in cell else ({}, {})
    E = g.logit_graph(N, cell["deg"], th, np.stack(list(S.values()), 1) if S else np.zeros((N, 0), bool), list(eta.values()), rng)
    for _ in range(cell.get("rounds", 1) if cell.get("closure") else 0): E = g.close_triangles(E, N, cell["closure"], rng)
    if cell.get("rerandomise"): E = randomise_keep_triangles(E, N, rng)
    return E, S, eta

def run(a):
    cfg, cid, rep = a; cell = cfg["cells"][cid]; t0 = time.time(); rng = np.random.default_rng([cfg["master_seed"], cell["id"], rep]); N = cell["N"]; E, S, eta = make(cell, N, rng); B, C = split_edges(E, cfg["eps"], rng)
    if S:
        if cell["design"] == "base":
            o = np.argsort(np.bincount(B.ravel(), minlength=N) + 1e-6 * rng.random(N)); S["null_low_degree"], S["null_hubs"] = col(N, o[:cell["size"]]), col(N, o[-cell["size"]:]); eta |= dict(null_low_degree=0., null_hubs=0.)
    else: S = probe_sets(B, N, rng)
    names = list(S); M = np.stack([S[n] for n in names], 1); keep, _, _ = select_identifiable(M, B, cfg["tau"]); F = M[:, keep]; K = len(keep); R = chains_needed(K, cfg["alpha"]); seed = int(rng.integers(2**31)); stop = cfg["alpha"] / harmonic(K); out = {}
    for tag, f in {"current": None, **{k: v for k, v in cfg["variants"].items() if k in cell.get("variants", cfg["variants"])}}.items():
        t = time.time(); 
        try: o = swap_test_fast(C, B, F, R, seed, stop, cfg["L_mult"]) if f is None else triangle_test(C, B, F, R, seed, stop, f["L_mult"], float(f["lam"]), step_cap=cfg["step_cap"])
        except RuntimeError:
            out[tag] = None; continue                                         # recorded and counted in the analysis, never dropped
        out[tag] = dict(p=o["p"].round(6).tolist(), certified=step_up(o["p"], cfg["alpha"]).tolist(), acceptance=round(float(o["acceptance"].mean()), 4), seconds=round(time.time() - t, 2)) | ({} if f is None else dict(return_rate=round(float(o["return_rate"].mean()), 4)))
    return dict(cell=cid, rep=rep, N=N, edges=len(E), hidden=len(C), transitivity=round(transitivity(E, N), 4), R=R, names=[names[k] for k in keep], size=F.sum(0).tolist(), eta=[eta.get(names[k], 0.) for k in keep] if eta else None, planted=[n for n in eta if eta[n] > 0], tests=out, seconds=round(time.time() - t0, 2))

def code_hash():
    h = hashlib.sha256()
    for f in sorted([*ROOT.glob("algorithms/*.py"), ROOT / "data/generators.py", ROOT / "experiments/calibration.py", ROOT / "experiments/triangle_gate.py"]): h.update(f.read_bytes())
    return h.hexdigest()[:16]

def main(cfg, path, tag):
    jobs = [(cfg, c, r) for c, v in cfg["cells"].items() for r in range(v["reps"])]; jobs.sort(key=lambda j: (-cfg["cells"][j[1]].get("deg", 0), j[2])); t = time.time(); path.parent.mkdir(parents=True, exist_ok=True); res = []
    with ProcessPoolExecutor(cfg["workers"]) as ex, open(path, "w") as f:
        for q in as_completed([ex.submit(run, j) for j in jobs]): r = q.result(); res.append(r); f.write(json.dumps(r | tag) + "\n"); f.flush()
    print("runs", len(res), "wall seconds", round(time.time() - t), tag, flush=True); return res

if __name__ == "__main__":
    raw = (ROOT / "configs/triangle_gate.json").read_bytes(); main(json.loads(raw), ROOT / "results/triangle_gate/runs.jsonl", dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()))
