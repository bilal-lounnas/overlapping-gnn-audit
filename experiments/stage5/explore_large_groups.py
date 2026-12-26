"""EXPLORATORY, written after the stage 5 verdict: are the surviving false groups just the whole shuffled half? Changes no verdict."""
import json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; R = [json.loads(l) for l in open(ROOT / "results/stage5/runs.jsonl")]
X = {(r["part"], r["unit"], r["rep"], r["detector"]): r for r in R}; US = list(dict.fromkeys(r["unit"] for r in R)); US.sort(); reps = lambda u: sorted({r["rep"] for r in R if r["unit"] == u})
RULES = ("none", "seed", "poisson", "test", "oslom_hint", "oslom_alone"); out = {}


def cover(p, u, k, d, q):
    r = X[p, u, k, d]
    if q in ("none", "seed"): return [(x, np.array(x["stability"], float) > (.7 if q == "seed" else -1)) for x in r["runs"]]
    if q in ("poisson", "test"): return [(r["split"], np.array(r["split"][q], bool))]
    x = X[p, u, k, "oslom"][q] if q == "oslom_alone" else r[q]; return [(x, np.ones(len(x["size"]), bool))]


# share of the shuffled half that a false group covers = size * shuffled share / (N/2)
def score(p, u, d, q, limit):
    F, hit, base = [], 0., 0.
    for k in reps(u):
        h = X[p, u, k, d]["N"] / 2; g = []
        for x, keep in cover(p, u, k, d, q):
            z, s, b = (np.array(x[c], float) for c in ("size", "shuffled", "best")); f = (s >= .8); t = ~f & (b >= .5); ok = keep & ~(f & (z * s / h > limit)); a, n = (ok & f).sum(), (ok & t).sum(); g.append((a / max(1, a + n), len({l for i in np.where(ok & t)[0] for l in x["match"][i]})))
        F.append(np.mean([a for a, _ in g])); hit += np.mean([n for _, n in g]); base += np.mean([len({l for i in range(len(x["size"])) if x["shuffled"][i] < .8 and x["best"][i] >= .5 for l in x["match"][i]}) for x, _ in cover(p, u, k, d, "none")])
    return float(np.mean(F)), float(hit / base)


for d in ("nocd", "ucode", "dsfocd"):
    print("\n##", d); print("share of shuffled half covered by false groups the seed rule keeps: median, share of them covering > 50%")
    for u in US:
        c = [z * s / (X[p, u, k, d]["N"] / 2) for p in ("A0", "A1") for k in reps(u) for x, keep in cover(p, u, k, d, "seed") for z, s, m in zip(x["size"], x["shuffled"], keep) if m and s >= .8]
        cc = [z / X["C", u, k, d]["N"] for k in reps(u) for x in X["C", u, k, d]["runs"] for z, s in zip(x["size"], x["stability"]) if s > .7]
        print(f"  {u:8} n {len(c):4}", (f"median {np.median(c):.2f} >50%: {np.mean(np.array(c) > .5):.2f}" if c else ""), "| part C kept", len(cc), (f"median share of graph {np.median(cc):.2f}" if cc else ""))
    for limit in (9, .5, .25):
        for q in RULES:
            S = {u: [score(p, u, d, q, limit) for p in ("A0", "A1")] for u in US}; n = sum(all(a <= .1 and b >= .8 for a, b in v) for v in S.values()); out[f"{d}|{limit}|{q}"] = dict(passes=n, units=S)
            print(f" limit {limit:4} {q:12} passes {n}", " ".join(f"{100*v[0][0]:.0f},{100*v[1][0]:.0f}" for v in S.values()))
(ROOT / "results/stage5/exploratory_large_groups.json").write_text(json.dumps(out, indent=1))
