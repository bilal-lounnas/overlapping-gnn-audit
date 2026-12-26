"""Gate 1, last attempt: triangle counts fixed at every node, on new graphs. Same graphs and splits for all tests. No GNN.
Protocol: docs/10_node_triangle_protocol.md. Cells: configs/node_triangle_gate.json. Graph code is that of triangle_gate.py.
Usage: python experiments/node_triangle_gate.py
"""
import hashlib, json, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from algorithms.swap_test_fast import swap_test_fast
from algorithms.triangle_test import triangle_test
from algorithms.triangle_test_node import node_triangle_test
from algorithms.splitting import split_edges
from algorithms.identifiability import select_identifiable
from algorithms.multiple_testing import chains_needed, harmonic, step_up
from experiments.calibration import probe_sets, col
from experiments.triangle_gate import make, transitivity

def run(a):
    cfg, cid, rep = a; cell = cfg["cells"][cid]; t0 = time.time(); rng = np.random.default_rng([cfg["master_seed"], cell["id"], rep]); N = cell["N"]; E, S, eta = make(cell, N, rng); B, C = split_edges(E, cfg["eps"], rng)
    if S:
        if cell["design"] == "base":
            o = np.argsort(np.bincount(B.ravel(), minlength=N) + 1e-6 * rng.random(N)); S["null_low_degree"], S["null_hubs"] = col(N, o[:cell["size"]]), col(N, o[-cell["size"]:]); eta |= dict(null_low_degree=0., null_hubs=0.)
    else: S = probe_sets(B, N, rng)
    names = list(S); M = np.stack([S[n] for n in names], 1); keep, _, _ = select_identifiable(M, B, cfg["tau"]); F = M[:, keep]; K = len(keep); R = chains_needed(K, cfg["alpha"]); seed = int(rng.integers(2**31)); stop = cfg["alpha"] / harmonic(K); out = {}
    for tag, f in {"current": None, **{k: v for k, v in cfg["variants"].items() if k in cell.get("variants", cfg["variants"])}}.items():
        t = time.time(); 
        try: o = swap_test_fast(C, B, F, R, seed, stop, cfg["L_mult"]) if f is None else node_triangle_test(C, B, F, R, seed, stop, f["L_mult"], float("inf"), 1) if f["kind"] == "node" else triangle_test(C, B, F, R, seed, stop, f["L_mult"], float(f["lam"]), step_cap=cfg["step_cap"])
        except RuntimeError:
            out[tag] = None; continue                                         # recorded and counted in the analysis, never dropped
        out[tag] = dict(p=o["p"].round(6).tolist(), certified=step_up(o["p"], cfg["alpha"]).tolist(), acceptance=round(float(o["acceptance"].mean()), 4), seconds=round(time.time() - t, 2)) | ({} if f is None else dict(return_rate=round(float(o["return_rate"].mean()), 4), moved=round(float(o["moved"].mean()), 4) if "moved" in o else None))
    return dict(cell=cid, rep=rep, N=N, edges=len(E), hidden=len(C), transitivity=round(transitivity(E, N), 4), R=R, names=[names[k] for k in keep], size=F.sum(0).tolist(), eta=[eta.get(names[k], 0.) for k in keep] if eta else None, planted=[n for n in eta if eta[n] > 0], tests=out, seconds=round(time.time() - t0, 2))

def code_hash():
    h = hashlib.sha256()
    for f in sorted([*ROOT.glob("algorithms/*.py"), ROOT / "data/generators.py", ROOT / "experiments/calibration.py", ROOT / "experiments/triangle_gate.py", ROOT / "experiments/node_triangle_gate.py"]): h.update(f.read_bytes())
    return h.hexdigest()[:16]

def main(cfg, path, tag):
    jobs = [(cfg, c, r) for c, v in cfg["cells"].items() for r in range(v["reps"])]; jobs.sort(key=lambda j: (-cfg["cells"][j[1]].get("deg", 0), j[2])); t = time.time(); path.parent.mkdir(parents=True, exist_ok=True); res = []
    with ProcessPoolExecutor(cfg["workers"]) as ex, open(path, "w") as f:
        for q in as_completed([ex.submit(run, j) for j in jobs]): r = q.result(); res.append(r); f.write(json.dumps(r | tag) + "\n"); f.flush()
    print("runs", len(res), "wall seconds", round(time.time() - t), tag, flush=True); return res

if __name__ == "__main__":
    raw = (ROOT / "configs/node_triangle_gate.json").read_bytes(); main(json.loads(raw), ROOT / "results/node_triangle_gate/runs.jsonl", dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()))
