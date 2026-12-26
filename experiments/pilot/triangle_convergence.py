"""PILOT (master 777002): does the false-alarm rate of the triangle-aware test settle as chains get longer?"""
import pathlib, sys, json
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.triangle_gate import main
b = dict(N=500, deg=10); cells = {"null_tri0": dict(id=1, reps=60, **b), "null_tri25": dict(id=2, closure=.25, reps=60, **b), "null_tri50": dict(id=3, closure=.5, reps=60, **b), "null_tri25_rerandomised": dict(id=4, closure=.25, rerandomise=True, reps=60, **b), "null_tri50_rerandomised": dict(id=5, closure=.5, rerandomise=True, reps=60, **b)}
V = {f"lam{l}_L{m}": dict(lam=l, L_mult=m) for l, m in (("inf", 4), ("inf", 16), ("inf", 64), ("inf", 256), ("2", 4), ("2", 16), ("2", 64), ("2", 256))}
if __name__ == "__main__":
    res = main(dict(master_seed=777002, alpha=.05, eps=.2, tau=.1, L_mult=4, workers=5, pilot=True, step_cap=100, variants=V, cells=cells), ROOT / "results/pilot/triangle_convergence.jsonl", {})
    for c in cells:
        q = [r for r in res if r["cell"] == c]; print(c, "n", len(q), "transitivity", round(np.mean([r["transitivity"] for r in q]), 3), {v: round(np.mean([any(r["tests"][v]["certified"]) for r in q if r["tests"][v]]), 3) for v in ("current", *V)}, "failed walks", sum(r["tests"][v] is None for r in q for v in V))
