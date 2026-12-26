"""Decision rule of docs/21_stage5_protocol.md, sections 5-7. Usage: python experiments/stage5/analyse_seed_rule.py [file]"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); BINS = (3, 10, 20, 40, 10**9)


def count(x, keep, cfg, sizes):
    """One cover after a rule: false discovery rate, matched labels, counts, by size."""
    keep = np.asarray(keep, bool); z = np.array(x["size"]); f = np.array(x["shuffled"], float) >= cfg["false_share"]; r = ~f & (np.array(x["best"], float) >= cfg["real_f1"]); hit = {l for i in np.where(keep & r)[0] for l in x["match"][i]}; a, b = int((keep & f).sum()), int((keep & r).sum()); m = ~f & ~r
    return dict(fdr=a / max(1, a + b), false=a, real=b, between=int((keep & m).sum()), between_all=int(m.sum()), matched=len(hit), labels=len(sizes), by_size=[sum(BINS[i] <= sizes[l] < BINS[i + 1] for l in hit) for i in range(4)], false_by_size=[int((keep & f & (z >= BINS[i]) & (z < BINS[i + 1])).sum()) for i in range(4)])


def covers(r, rule, cfg, cut=None):
    """The (cover, keep) pairs a rule gives for one job; the seed rule and 'none' use all three runs."""
    if rule == "none": return [(x, np.ones(len(x["size"]), bool)) for x in r["runs"]]
    if rule in ("seed", "seed_own_cutoff"): c = cfg["cutoff"] if rule == "seed" else cut; return [(x, np.array(x["stability"], float) > c) for x in r["runs"]]
    if rule in ("poisson", "test"): return [(r["split"], np.array(r["split"][rule], bool))]
    return [(r[rule], np.ones(len(r[rule]["size"]), bool))]


def pooled(D, base):
    """D, base: per graph, lists of counts. False discovery rate averaged over runs then graphs; retention pooled over the unit."""
    m = lambda X, k: float(sum(np.mean([c[k] for c in g]) for g in X)); hit = m(base, "matched"); bs = lambda X, k, i: float(sum(np.mean([c[k][i] for c in g]) for g in X))
    return dict(graphs=len(D), fdr=round(float(np.mean([np.mean([c["fdr"] for c in g]) for g in D])), 4), retention=round(m(D, "matched") / hit, 4) if hit else None, matched=round(m(D, "matched"), 1), false=round(m(D, "false"), 1), real=round(m(D, "real"), 1), between_kept=round(m(D, "between") / max(1e-9, m(D, "between_all")), 3), recovery=round(m(D, "matched") / max(1, m(D, "labels")), 4), retention_by_size=[round(bs(D, "by_size", i) / b, 3) if (b := bs(base, "by_size", i)) else None for i in range(4)], false_kept_by_size=[round(bs(D, "false_by_size", i) / b, 3) if (b := bs(base, "false_by_size", i)) else None for i in range(4)])


def unit_verdict(seed, none, cfg):
    """seed, none: {version: pooled}. 'pass', 'fail' (with the reasons) or 'not evaluable'."""
    if any(n["false"] < cfg["min_count"] or n["matched"] < cfg["min_count"] for n in none.values()): return "not evaluable", []
    why = [f"{v} error" for v, s in seed.items() if s["fdr"] > cfg["fdr_limit"] + 1e-12] + [f"{v} retention" for v, s in seed.items() if s["retention"] < cfg["retention"] - 1e-12]; return ("fail", why) if why else ("pass", [])


def verdict(U):
    n = [v for v, _ in U.values()]; return "supported" if n.count("pass") >= 7 else "not supported" if n.count("fail") >= 3 else "open"


def matched_difference(x, cut, factor):
    """Part B: best F1 of kept minus mean best F1 of removed communities of similar size; mean over kept ones with a partner."""
    z, b, k = np.array(x["size"], float), np.array(x["best"], float), np.array(x["stability"], float) > cut; D = []
    for i in np.where(k)[0]:
        j = ~k & (z <= z[i] * factor) & (z >= z[i] / factor)
        if j.any(): D.append(b[i] - b[j].mean())
    return (float(np.mean(D)) if D else None), len(D), int(k.sum())


def main(path):
    cfg = json.loads((ROOT / "configs/stage5.json").read_text()); R = [json.loads(l) for l in open(path)]; X = {(r["part"], r["unit"], r["rep"], r["detector"]): r for r in R}; g = {}
    for r in R: g.setdefault((r["part"], r["unit"], r["rep"]), set()).add((r["graph_hash"]))
    s = {}
    for r in R:
        if "split_hash" in r: s.setdefault((r["part"], r["unit"], r["rep"]), set()).add(r["split_hash"])
    out = dict(runs=len(R), versions=sorted({(r["config_hash"], r["code_version"]) for r in R}), same_graphs=all(len(v) == 1 for v in g.values()), same_splits=all(len(v) == 1 for v in s.values())); print(out); reps = {u: sorted({r["rep"] for r in R if r["unit"] == u}) for u in cfg["units"]}
    for d in cfg["detectors"]:
        T = {}; own = {(u, k): max([v for x in X["C", u, k, d]["runs"] for v in x["stability"]], default=0.) for u in cfg["units"] for k in reps[u]}
        for u in cfg["units"]:
            T[u] = {}
            for p in ("A0", "A1"):
                J = [X[p, u, k, d] for k in reps[u]]; cnt = lambda rule: [[count(x, k, cfg, r["label_sizes"]) for x, k in covers(r, rule, cfg, own[u, r["rep"]])] for r in J]; base = cnt("none"); T[u][p] = {q: pooled(cnt(q), base) for q in ("none", "seed", "seed_own_cutoff", "poisson", "test", "oslom_hint")}
                T[u][p]["oslom_alone"] = pooled([[count(x, k, cfg, r["label_sizes"]) for x, k in covers(r, "oslom_alone", cfg)] for r in (X[p, u, k, "oslom"] for k in reps[u])], base)
                T[u][p]["quality"] = {q: {m: round(float(np.mean([(r["quality"][q] or {}).get(m, 0.) for r in J])), 4) for m in J[0]["quality"]["none"] or {}} for q in ("none", "seed")}
        U = {u: unit_verdict({p: T[u][p]["seed"] for p in T[u]}, {p: T[u][p]["none"] for p in T[u]}, cfg) for u in T}; v = verdict(U); print(f"\n{d}: {v}")
        for u in T: print(f" {u:8} {U[u][0]:13} {U[u][1]}"); [print(f"    {p} {q:16} FDR {o['fdr']:.3f} retention {o['retention']} matched {o['matched']} false {o['false']} between kept {o['between_kept']}") for p in T[u] for q, o in T[u][p].items() if q != "quality"]
        B, C = {}, {}
        for u in cfg["units"]:
            D = [matched_difference(x, cfg["cutoff"], cfg["size_factor"]) for k in reps[u] for x in X["B", u, k, d]["runs"]]; e = [a for a, _, _ in D if a is not None]; J = [X["B", u, k, d] for k in reps[u]]
            B[u] = dict(difference=round(float(np.mean(e)), 4) if e else None, pairs=sum(n for _, n, _ in D), kept=sum(n for _, _, n in D), reported=sum(len(x["size"]) for r in J for x in r["runs"]), quality={q: {m: round(float(np.mean([(r["quality"][q] or {}).get(m, 0.) for r in J])), 4) for m in J[0]["quality"]["none"] or {}} for q in ("none", "seed")})
            c = [sum(np.array(x["stability"], float) > cfg["cutoff"]) for k in reps[u] for x in X["C", u, k, d]["runs"]]; C[u] = dict(share_with_any=round(float(np.mean([n > 0 for n in c])), 3), mean_kept=round(float(np.mean(c)), 2), own_cutoff=round(float(np.mean([own[u, k] for k in reps[u]])), 3)); print("  B", u, {k: w for k, w in B[u].items() if k != "quality"}, "C", C[u])
        out[d] = dict(verdict=v, units=U, A=T, B=B, C=C)
    if path == ROOT / "results/stage5/runs.jsonl": (ROOT / "results/stage5/summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/stage5/runs.jsonl")
