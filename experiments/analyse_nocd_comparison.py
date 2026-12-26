"""Tables for docs/06_nocd_comparison_protocol.md. Written and frozen before comparison results were seen."""
import csv, json, pathlib
import numpy as np
from scipy.stats import wilcoxon, beta, t as student
ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/nocd_comparison"; CFG = json.loads((ROOT / "configs/nocd_comparison.json").read_text())
R = [json.loads(l) for s in ("real", "mag", "synthetic", "null") if (OUT / f"{s}.jsonl").exists() for l in open(OUT / f"{s}.jsonl")]
for n, (_, k) in CFG["real"].items(): assert sum(r["dataset"] == n for r in R) == k, n
A = {"1": "1_nocd_all", "1h": "1h_heldout_K_all", "2": "2_nocd_B", "2h": "2h_heldout_K", "2i": "2i_identifiable_only", "3": "3_nocd_test", "2r": "2r_random_removal", "2l": "2l_top_lift", "7": "7_nocd_test_refit", "o1": "o1_all", "o2": "o2_B", "o2i": "o2i_identifiable_only", "o2r": "o2r_random_removal", "o3": "o3_test"}
def val(d, a, m): return np.array([r["metrics"][A[a]].get(m, np.nan) for r in sorted(R, key=lambda r: r["rep"]) if r["dataset"] == d])
def show(name, rows):
    with open(OUT / name, "w", newline="") as f: w = csv.writer(f); w.writerows(rows)
    print("\n" + name); w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]; [print("  ".join(str(x).ljust(k) for x, k in zip(r, w))) for r in rows]
real, syn = list(CFG["real"]), list(CFG["synthetic"])
for m in ("onmi", "omega", "f1", "precision", "recall", "jaccard", "coverage", "K_hat"):
    show(f"table_{m}.csv", [["dataset", *A]] + [[d, *(("%.1f" if m == "K_hat" else "%.3f") % np.mean(val(d, a, m)) for a in A)] for d in real + syn])
rows = [["metric", "contrast", *real, "positive", "negative", "mean", "wilcoxon_p", "holm_p", "verdict"]]; PR = [("3", "2i"), ("3", "2"), ("3", "2h"), ("7", "1h")]; SE = [("3", "2r"), ("3", "2l"), ("2", "1"), ("2i", "2"), ("7", "3"), ("7", "1"), ("o3", "o2i"), ("o3", "o2"), ("o3", "o2r")]
for m in ("onmi", "omega"):
    P = []
    for a, b in PR + (SE if m == "onmi" else [x for x in SE if "r" not in x[1]]):
        d = np.array([np.mean(val(x, a, m) - val(x, b, m)) for x in real]); p = wilcoxon(d).pvalue if np.any(d) else 1.; pos, neg = int((d > 1e-12).sum()), int((d < -1e-12).sum()); P.append((a, b, d, p, pos, neg))
    ps = np.array([x[3] for x in P[:4]]); o = np.argsort(ps); h = np.empty(4); c = 0.
    for i, k in enumerate(o): c = max(c, min(1, (4 - i) * ps[k])); h[k] = c
    for i, (a, b, d, p, pos, neg) in enumerate(P): rows.append([m, f"{a}-{b}" + (f" (P{i+1})" if i < 4 else ""), *("%+.3f" % x for x in d), pos, neg, "%+.3f" % d.mean(), "%.3f" % p, "%.3f" % h[i] if i < 4 else "", ("supported" if pos >= 7 else "harmful" if neg >= 7 else "inconclusive") if i < 4 else ""])
show("table_contrasts.csv", rows)
rows = [["dataset", "contrast", "mean", "low95", "high95", "seeds"]]
for d in real + syn:
    for a, b in PR + [("3", "2r")]: x = val(d, a, "onmi") - val(d, b, "onmi"); n = len(x); hw = student.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5; rows.append([d, f"{a}-{b}", "%+.3f" % x.mean(), "%+.3f" % (x.mean() - hw), "%+.3f" % (x.mean() + hw), n])
show("table_within_dataset.csv", rows)
rows = [["dataset", "K_true", "candidates", "identifiable", "certified", "heldout_K", "certified(true K)", "min_acceptance", "test_minutes", "fit_minutes_per_run"]]
for d in real + syn:
    q = [r for r in R if r["dataset"] == d]; f = lambda g: "%.1f" % np.mean([g(r) for r in q]); rows.append([d, q[0]["K_true"], f(lambda r: r["test"]["Kmax"]["candidates"]), f(lambda r: r["test"]["Kmax"]["identifiable"]), f(lambda r: sum(r["test"]["Kmax"].get("rejected", []))), f(lambda r: r["test"]["heldout"]["K"]), f(lambda r: sum(r["test"]["true"].get("rejected", []))), "%.3f" % np.mean([min(r["test"]["Kmax"].get("acceptance", [0])) for r in q]), f(lambda r: r["seconds"]["test_Kmax"] / 60), f(lambda r: sum(v for k, v in r["seconds"].items() if not k.startswith(("test", "metrics"))) / 60)])
show("table_test.csv", rows)
rows = [["graphs_without_communities", "graphs", "NOCD_reports_any", "NOCD_mean_K", "NOCD_coverage", "certified_any", "low95", "high95"]]
for d in CFG["null"]:
    q = [r for r in R if r["dataset"] == d]; n = len(q); k = sum(r["metrics"][A["3"]]["K_hat"] > 0 for r in q); rows.append([d, n, "%.2f" % np.mean([r["metrics"][A["2"]]["K_hat"] > 0 for r in q]), "%.1f" % np.mean([r["metrics"][A["2"]]["K_hat"] for r in q]), "%.2f" % np.mean([r["metrics"][A["2"]]["coverage"] for r in q]), k, "%.3f" % (beta.ppf(.025, k, n - k + 1) if k else 0), "%.3f" % (beta.ppf(.975, k + 1, n - k) if k < n else 1)])
show("table_null.csv", rows); show("table_unmatched.csv", [["dataset", *[a for a in A if a not in ("2r", "o2r")]]] + [[d, *("%.2f" % np.nanmean(val(d, a, "unmatched_share")) for a in A if a not in ("2r", "o2r"))] for d in syn])
print("\nhashes", {(r["config_hash"], r["code_version"]) for r in R}, "runs", len(R))
