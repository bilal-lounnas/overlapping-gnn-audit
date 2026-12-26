"""Decision rule of docs/15_stage3_protocol.md, section 5. Usage: python experiments/stage3/analyse_warning_signs.py [file]"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from evaluation.signals import auc_matrix
from experiments.stage2.analyse_null_graphs import cp
LOW = -1e18
SIG = {"T": lambda r: LOW if r["test"]["adjusted"] is None else -np.log10(r["test"]["adjusted"]), "S1_gain": lambda r: LOW if r["gain"] is None else r["gain"], "S2_agreement": lambda r: r["agreement"] if min(r["communities"][1:]) else LOW,
       "S3_mod_z": lambda r: r["modularity_z"] if r["communities"][1] else LOW, "S4_modularity": lambda r: r["modularity"] if r["communities"][1] else LOW}


def resample(eff, n0, B, rng):
    """Bootstrap counts of planted graphs (within each effect value) and of graphs without communities."""
    c1 = np.zeros((B, len(eff)))
    for e in np.unique(eff): i = np.where(eff == e)[0]; c1[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), B)
    return c1, rng.multinomial(n0, np.full(n0, 1 / n0), B).astype(float)


def verdict(D, margin):
    """D: bootstrap differences (signals, B), AUC of the test minus AUC of each signal."""
    k = len(D); up = np.quantile(D, 1 - .05 / k, axis=1); lo = np.quantile(D, .05, axis=1)
    return ("not supported" if (up < margin).any() else "supported" if (lo > 0).all() else "open"), lo, up


def main(path):
    cfg = json.loads((ROOT / "configs/stage3.json").read_text()); R = [json.loads(l) for l in open(path)]; out = dict(runs=len(R), versions=sorted({(r["config_hash"], r["code_version"]) for r in R})); g = {}
    for r in R: g.setdefault((r["mix"], r["planted"], r["rep"]), set()).add((r["graph_hash"], r["split_hash"]))
    out["same_graphs"] = all(len(v) == 1 for v in g.values()); print(out)
    rate = lambda v: dict(k=int(sum(v)), n=len(v), interval=[round(x, 3) for x in cp(int(sum(v)), len(v))])
    for mix in cfg["mixes"]:
        for d in cfg["detectors"]:
            P, Z = ([r for r in sorted(R, key=lambda r: r["rep"]) if r["mix"] == mix and r["detector"] == d and r["planted"] == z] for z in (1, 0)); eff = np.array([r["effect"] for r in P]); x = {}; out[f"{mix}/{d}"] = x
            if d == "oslom":
                x |= dict(false_alarm=rate([r["oslom_alarm"] for r in Z]), detection=rate([r["oslom_alarm"] for r in P]), controls={c: round(float(auc_matrix([r[c] for r in P], [r[c] for r in Z]).mean()), 3) for c in ("transitivity", "max_degree")}); print(mix, d, x); continue
            W = {k: auc_matrix([f(r) for r in P], [f(r) for r in Z]) for k, f in SIG.items()}; c1, c0 = resample(eff, len(Z), cfg["bootstrap"], np.random.default_rng([1, cfg["master_seed"]])); A = {k: ((c1 @ w) * c0).sum(1) / w.size for k, w in W.items()}; S = list(SIG)[1:]
            v, lo, up = verdict(np.stack([A["T"] - A[k] for k in S]), cfg["margin"]); x["verdict"] = v + ("" if mix == "M1" and d != "leiden" else " (does not decide)")
            x["auc"] = {k: dict(auc=round(float(w.mean()), 3), interval=np.quantile(A[k], [.025, .975]).round(3).tolist(), per_effect={str(e): round(float(w[eff == e].mean()), 3) for e in np.unique(eff)}) for k, w in W.items()}
            x["difference"] = {k: dict(D=round(float(W["T"].mean() - W[k].mean()), 3), lower=round(float(lo[i]), 3), upper=round(float(up[i]), 3)) for i, k in enumerate(S)}
            x["at_threshold"] = {n: dict(false_alarm=rate([f(r) for r in Z]), detection=rate([f(r) for r in P])) for n, f in dict(T=lambda r: r["test"]["certified"] > 0, S1_gain=lambda r: (r["gain"] or 0) > 0, S3_mod_z=lambda r: r["above_all_copies"]).items()}
            print(f"\n{mix} {d}: {x['verdict']}")
            for k in SIG: print(f"  {k:14}", x["auc"][k], x["difference"].get(k, ""))
            for k, y in x["at_threshold"].items(): print("   threshold", k, y)
    if path == ROOT / "results/stage3/runs.jsonl": (ROOT / "results/stage3/summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/stage3/runs.jsonl")
