"""PILOT (master 778002): false alarms, power and cost of the per-node test against chain length."""
import pathlib, sys, json
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.node_triangle_gate import main
V = {f"node{m}": dict(kind="node", L_mult=m) for m in (16, 64, 256)}; b = dict(N=500, deg=10); p = dict(design="base", q=5, size=100, on=.3, om=2, N=1000)
cells = {"null_tri0": dict(id=1, reps=30, **b), "null_tri25": dict(id=2, closure=.25, reps=40, **b), "null_tri50": dict(id=3, closure=.5, reps=30, **b), "base_d10": dict(id=4, deg=10, reps=5, **p), "weak_d10": dict(id=5, deg=10, eta=.7, reps=10, **p), "weak_d10_tri25": dict(id=6, deg=10, eta=.7, closure=.25, reps=10, **p), "base_d30": dict(id=7, deg=30, reps=3, variants=["node16"], **p)}
if __name__ == "__main__":
    res = main(dict(master_seed=778002, alpha=.05, eps=.2, tau=.1, L_mult=4, workers=5, step_cap=100, variants=V, cells=cells), ROOT / "results/pilot/node_length.jsonl", {})
    for c in cells:
        q = [r for r in res if r["cell"] == c]; print(c, len(q), "K", np.mean([len(r["names"]) for r in q]), "R", np.mean([r["R"] for r in q]))
        for v in q[0]["tests"]:
            t = [r["tests"][v] for r in q]; pw = np.mean([sum(k for k, e in zip(x["certified"], r["eta"]) if e > 0) / len(r["planted"]) for x, r in zip(t, q)]) if q[0]["planted"] else None
            print("   ", v, "any certified", round(np.mean([any(x["certified"]) for x in t]), 3), "power", pw, "seconds", round(np.mean([x["seconds"] for x in t]), 1), "moved", t[0].get("moved"))
