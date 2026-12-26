"""PILOT for Gate 1 on its own seeds (master 777001): chooses lam and walk length, and finds closure settings by transitivity."""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.triangle_gate import main, make, transitivity
base = dict(design="base", q=5, size=100, on=.3, om=2, N=1000)
cells = {"null_tri25": dict(id=1, N=500, deg=10, closure=.25, reps=40), "null_tri50": dict(id=2, N=500, deg=10, closure=.5, reps=40), "weak_d10": dict(id=3, deg=10, eta=.7, reps=15, **base), "sizes_d10": dict(id=4, design="sizes", N=1000, deg=10, reps=15), "base_d30": dict(id=5, deg=30, reps=4, **base)}
V = {f"lam{l}_L{m}": dict(lam=l, L_mult=m) for l, m in (("inf", 4), ("4", 4), ("2", 4), ("1", 4), ("2", 16))}
if __name__ == "__main__":
    res = main(dict(master_seed=777001, alpha=.05, eps=.2, tau=.1, L_mult=4, workers=5, pilot=True, step_cap=30, variants=V, cells=cells), ROOT / "results/pilot/triangle_pilot.jsonl", {})
    for c in cells:
        q = [r for r in res if r["cell"] == c]; print(c, "n", len(q), "transitivity", round(np.mean([r["transitivity"] for r in q]), 3))
        for v in ("current", *V):
            x = [r["tests"][v] for r in q]
            if any(y is None for y in x): print(f"  {v:10s} walk failed on {sum(y is None for y in x)} graphs"); continue
            s = f"  {v:10s} any {np.mean([any(y['certified']) for y in x]):.2f}"
            if q[0]["eta"]: s += f" power {np.mean([sum(k for k, e in zip(y['certified'], r['eta']) if e > 0) / len(r['planted']) for y, r in zip(x, q)]):.2f} false/graph {np.mean([sum(k for k, e in zip(y['certified'], r['eta']) if e <= 0) for y, r in zip(x, q)]):.2f}"
            print(s, "accept", round(np.mean([y["acceptance"] for y in x]), 3), "return", round(np.mean([y.get("return_rate", 1) for y in x]), 3), "sec", round(np.mean([y["seconds"] for y in x]), 1))
