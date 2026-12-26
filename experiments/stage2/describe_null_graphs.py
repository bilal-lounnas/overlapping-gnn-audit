"""Descriptive additions to step B, written AFTER seeing the results (exploratory, no decision depends on them).
Testable share, graphs with nothing testable, certified share, and lift of all / of larger (>= 20 members) communities."""
import collections, json, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; by = collections.defaultdict(list)
for l in open(ROOT / "results/stage2/null.jsonl"): r = json.loads(l); by[r["detector"], r["family"]].append(r)
out = {}
for (d, f), R in by.items():
    c = sum(r["candidates"] for r in R); i = sum(r["test"]["identifiable"] for r in R); s = sum(r["test"]["certified"] for r in R)
    L = [x for r in R for x in r["lift"]]; B = [x for r in R for x, z in zip(r["lift"], r["sizes"]) if z >= 20]; Z = [z for r in R for z in r["sizes"]]
    m = lambda v: round(float(np.median(v)), 2) if v else None
    out[f"{d}/{f}"] = x = dict(candidates=c, testable=i, certified=s, alarm_graphs_nothing_testable=sum(r["alarm"] and r["test"]["identifiable"] == 0 for r in R), size_median=m(Z), lift_median=m(L), lift_median_size20=m(B), n_size20=len(B))
    if f in ("er", "ht", "rand", "tri", "planted", "real"): print(f"{d:11}{f:8}", *x.values())
(ROOT / "results/stage2/null_descriptive.json").write_text(json.dumps(out, indent=1))
