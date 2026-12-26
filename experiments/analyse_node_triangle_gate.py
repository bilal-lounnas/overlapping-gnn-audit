"""Frozen analysis for the last attempt at Gate 1 (docs/10_node_triangle_protocol.md)."""
import collections, csv, json, pathlib
import numpy as np
from scipy.stats import beta
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/node_triangle_gate"
def cp(x, n): return (0. if x == 0 else beta.ppf(.025, x, n - x + 1)), (1. if x == n else beta.ppf(.975, x + 1, n - x))
def table(name, head, rows):
    with open(OUT / f"table_{name}.csv", "w", newline="") as f: csv.writer(f).writerows([head, *rows])
    print("\n" + name); w = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]; [print("  ".join(str(x).ljust(k) for x, k in zip(r, w))) for r in [head, *rows]]
cfg = json.loads((ROOT / "configs/node_triangle_gate.json").read_text()); D = collections.defaultdict(list)
for l in open(OUT / "runs.jsonl"): r = json.loads(l); D[r["cell"]].append(r)
for q in D.values(): q.sort(key=lambda r: r["rep"])
assert {c: len(q) for c, q in D.items()} == {c: v["reps"] for c, v in cfg["cells"].items()}
tags = ["current", *cfg["variants"]]; cert = lambda r, t: r["tests"][t]["certified"] if r["tests"][t] else [False] * len(r["names"])
fails = {(c, t): sum(r["tests"][t] is None for r in q) for c, q in D.items() for t in tags if t in q[0]["tests"]}; rows, any_ = [], {}
for c, q in D.items():
    if not c.startswith("null"): continue
    for t in q[0]["tests"]: x, n = sum(any(cert(r, t)) for r in q), len(q); any_[c, t] = cp(x, n); rows.append([c, round(np.mean([r["transitivity"] for r in q]), 3), t, n, x, round(x / n, 3), *(round(v, 3) for v in cp(x, n)), fails[c, t]])
table("false_alarms", ["cell", "transitivity", "test", "graphs", "with_certified_set", "share", "low95", "high95", "failed_walks"], rows)
rng = np.random.default_rng(1); rows, ratio = [], {}
for c, q in D.items():
    if c.startswith("null"): continue
    P = {t: np.array([sum(k for k, e in zip(cert(r, t), r["eta"]) if e > 0) / len(r["planted"]) for r in q]) for t in q[0]["tests"]}; b = rng.integers(len(q), size=(4000, len(q)))
    for t in P:
        fdp = np.array([sum(k for k, e in zip(cert(r, t), r["eta"]) if e <= 0) / max(sum(cert(r, t)), 1) for r in q]); rr = P[t][b].mean(1) / np.maximum(P["current"][b].mean(1), 1e-9); ratio[c, t] = P[t].mean() / P["current"].mean()
        rows.append([c, round(np.mean([r["transitivity"] for r in q]), 3), t, len(q), round(P[t].mean(), 3), round(ratio[c, t], 3), *(round(v, 3) for v in np.percentile(rr, [2.5, 97.5])), round(fdp.mean(), 4), fails[c, t]])
table("power", ["cell", "transitivity", "test", "graphs", "power", "ratio_to_current", "low95", "high95", "mean_false_share", "failed_walks"], rows)
acc = [[c, t, round(np.mean([r["tests"][t]["acceptance"] for r in q if r["tests"][t]]), 4), round(np.mean([r["tests"][t].get("return_rate", 1) for r in q if r["tests"][t]]), 3), round(np.mean([r["tests"][t]["seconds"] for r in q if r["tests"][t]]), 2)] for c, q in D.items() for t in q[0]["tests"]]
table("chains", ["cell", "test", "acceptance", "return_rate", "seconds"], acc)
a = any_["null_tri25", "node"][1] <= .10; b = {c: ratio[c, "node"] >= .8 for c in ("base_d10", "base_d30")}; print(f"\nGATE DECISION: node: false alarms {'pass' if a else 'FAIL'}, power {b}: {'PASS' if a and all(b.values()) else 'FAIL'}")
print("weak communities, power ratio:", {c: round(ratio[c, "node"], 3) for c in ("weak_d10", "weak_d10_tri25")})
v = [(c, "node") for c in ("null_tri0", "null_tri25_fixed_count", "null_tri50_fixed_count") if any_[c, "node"][0] > .05]; print("validity violations where assumptions hold:", v or "none")
moved = {c: round(float(np.mean([r["tests"]["node"]["moved"] for r in q])), 3) for c, q in D.items() if "node" in q[0]["tests"]}; print("share of hidden edges replaced by one walk:", moved)
