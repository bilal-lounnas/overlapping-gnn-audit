"""Tables for docs/04_calibration_protocol.md. Written and frozen before results were seen."""
import csv, json, pathlib, sys
import numpy as np
from scipy.stats import beta
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/calibration"
from algorithms.multiple_testing import step_up
CFG = json.loads((ROOT / "configs/calibration.json").read_text()); A = CFG["alpha"]; KINDS = dict(swap="p", binomial="p_binomial", hypergeometric="p_hypergeometric")

def cp(k, n, level=.95): a = (1 - level) / 2; return (0. if k == 0 else beta.ppf(a, k, n - k + 1)), (1. if k == n else beta.ppf(1 - a, k + 1, n - k))
def boot(x, B=4000): r = np.random.default_rng(0); m = x[r.integers(len(x), size=(B, len(x)))].mean(1); return tuple(np.quantile(m, [.025, .975]))
def write(n, rows):
    if rows:
        with open(OUT / n, "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
        print("\n" + n); w = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}; print(" ".join(k.ljust(w[k]) for k in w)); [print(" ".join(str(r[k]).ljust(w[k]) for k in w)) for r in rows]
f3 = lambda x: f"{x:.3f}"; ci = lambda t: f"[{t[0]:.3f},{t[1]:.3f}]"

def truth(cell, name): return cell["design"] == "two_block" or not name.startswith("null")

runs = {}
for st in ("global", "planted", "stress", "labels"):
    p = OUT / f"{st}.jsonl"
    if p.exists():
        for l in open(p): r = json.loads(l); runs.setdefault(r["cell"], []).append(r)
fail, glob, plant, single, lab = [], [], [], [], []
checks = {}
for c, rs in runs.items():
    cell = CFG["cells"][c]; assert len(rs) == cell["reps"], (c, len(rs)); n = len(rs)
    if cell["family"] == "real_labels":
        rej = [step_up(r["p"], A) for r in rs]; lab.append(dict(cell=c, labels_tested=[len(r["p"]) for r in rs], certified=[int(x.sum()) for x in rej], dropped=[len(r["dropped"]) for r in rs], untestable=[int((~np.array(r["testable"])).sum()) for r in rs], median_size_certified=[float(np.median(np.array(r["size"])[x])) if x.any() else 0 for r, x in zip(rs, rej)])); continue
    pl = cell["family"] == "planted"; row = dict(stage=cell["stage"], cell=c, graphs=n)
    null = lambda r: np.array([not (pl and truth(cell, x)) for x in r["names"]])
    for kind, key in KINDS.items():
        for dep in (("any", "prds") if kind == "swap" else ("any",)):
            fdp = []; pw = []
            for r in rs:
                rj = step_up(r[key], A, dep); z = null(r); fdp.append((rj & z).sum() / max(1, rj.sum()))
                if pl: pw.append(rj[~z].mean() if (~z).any() else np.nan)
            fdp = np.array(fdp); tag = kind + ("_BH" if dep == "prds" else "")
            row[tag] = f3(fdp.mean())
            if tag == "swap":
                iv = boot(fdp) if pl else cp(int((fdp > 0).sum()), n); row["swap_95ci"] = ci(iv)
                if cell["stage"] in ("global", "planted") and iv[0] > A: fail.append((c, "FDR", iv))
            if pl: row["power_" + tag] = f3(np.nanmean(pw))
    if not pl:
        for a in CFG["alpha_sensitivity"]: row[f"swap_a{a}"] = f3(np.mean([step_up(r["p"], a).any() for r in rs]))
    else:
        for a in CFG["alpha_sensitivity"]: row[f"swap_a{a}"] = f3(np.mean([(step_up(r["p"], a) & null(r)).sum() / max(1, step_up(r["p"], a).sum()) for r in rs]))
    (plant if pl else glob).append(row)
    for name in dict.fromkeys(x for r in rs for x in [*r["names"], *r["dropped"]]):
        g = [(r, r["names"].index(name)) for r in rs if name in r["names"]]
        if not g: single.append(dict(cell=c, set=name, null=not (pl and truth(cell, name)), graphs=0, dropped=n, p_le_05="", interval="", certified="", untestable="", mean_rho="", binomial="", hypergeometric="")); continue
        k = sum(r["p"][i] <= A for r, i in g); isnull = not (pl and truth(cell, name)); checks.setdefault(cell["stage"], []).append((isnull, c, name, k, len(g)))
        single.append(dict(cell=c, set=name, null=isnull, graphs=len(g), dropped=n - len(g), p_le_05=f3(k / len(g)), interval=ci(cp(k, len(g))), certified=f3(np.mean([step_up(r["p"], A)[i] for r, i in g])), untestable=f3(np.mean([not r["testable"][i] for r, i in g])),
                           mean_rho=f3(np.mean([r["residual_fraction"][i] for r, i in g])), binomial=f3(np.mean([r["p_binomial"][i] <= A for r, i in g])), hypergeometric=f3(np.mean([r["p_hypergeometric"][i] <= A for r, i in g]))))
for st in ("global", "planted"):
    cs = [x for x in checks.get(st, []) if x[0]]
    for _, c, name, k, m in cs:
        iv = cp(k, m, 1 - .05 / len(cs))
        if iv[0] > A: fail.append((c, "single test " + name, iv))
    print(st, "single-test checks:", len(cs))
write("table_no_communities.csv", glob); write("table_planted.csv", plant); write("table_single_tests.csv", single); write("table_labels.csv", lab)
print("\nCALIBRATION FAILURES (pre-specified rule):", fail or "none"); print("hashes:", {(r["config_hash"], r["code_version"]) for rs in runs.values() for r in rs})
