"""Decision rules of docs/12_stage2_protocol.md, section 6, applied to results/stage2/null.jsonl.
Writes results/stage2/null_summary.json and prints the tables. Usage: python experiments/stage2/analyse_null_graphs.py [file]"""
import collections, json, pathlib, sys
import numpy as np
from scipy.stats import beta
ROOT = pathlib.Path(__file__).resolve().parents[2]


def cp(k, n, a=.05):
    return (0. if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1. if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))) if n else (np.nan, np.nan)


def rate(rows, key):
    v = [bool(r.get(key)) for r in rows]; k, n = sum(v), len(v); lo, hi = cp(k, n); return dict(k=k, n=n, rate=round(k / n, 4) if n else None, lo=round(lo, 4), hi=round(hi, 4))


def main(path):
    cfg = json.loads((ROOT / "configs/stage2_null.json").read_text()); R = [json.loads(l) for l in open(path)]; by = collections.defaultdict(list)
    for r in R: by[(r["detector"], r["family"])].append(r)
    out = dict(runs=len(R), versions=sorted({(r["config_hash"], r["code_version"]) for r in R}), errors=[dict(detector=r["detector"], family=r["family"], rep=r["rep"], source=r["source"], error=r["error"][-300:]) for r in R if r["error"]])
    g = collections.defaultdict(set)
    for r in R: g[(r["family"], r["source"], r["rep"])].add((r["graph_hash"], r["split_hash"]))
    out["same_graphs_for_all_detectors"] = all(len(v) == 1 for v in g.values())
    q = [f for f, v in cfg["families"].items() if v["q"]]; out["detectors"] = {}
    for d, dc in cfg["detectors"].items():
        rows = [r for f in q for r in by[(d, f)]]; q1, q3 = rate(rows, "alarm"), rate(rows, "alarm_after_test")
        dec1 = "supported" if q1["lo"] > .5 else "not supported" if q1["hi"] < .5 else "open"; dec3 = "contradicted" if q3["lo"] > .05 else "no evidence against"
        fam = {}
        for f in cfg["families"]:
            rr = by[(d, f)]
            if not rr: continue
            ok = [r for r in rr if not r["error"]]; lifts = [max(r["lift"]) for r in ok if r.get("lift")]
            fam[f] = dict(alarm=rate(rr, "alarm"), after_test=rate(rr, "alarm_after_test"), errors=len(rr) - len(ok),
                          communities3=round(float(np.mean([r["communities3"] for r in ok])), 2) if ok else None, coverage=round(float(np.mean([r["coverage"] for r in ok])), 3) if ok else None,
                          certified_mean=round(float(np.mean([r.get("test", {}).get("certified", 0) for r in ok])), 2) if ok else None,
                          max_lift_median=round(float(np.median(lifts)), 2) if lifts else None, max_lift_q90=round(float(np.quantile(lifts, .9)), 2) if lifts else None,
                          onmi=round(float(np.mean([r["onmi"] for r in ok if "onmi" in r])), 4) if any("onmi" in r for r in ok) else None,
                          fit_seconds=round(float(np.mean([r["fit_seconds"] for r in ok])), 1) if ok else None)
            if f == "tri": fam[f]["after_node_test"] = rate(rr, "alarm_after_node_test")
        out["detectors"][d] = dict(gnn=dc["gnn"], reproduced=dc["reproduced"], Q1=q1 | dict(decision=dec1), Q3=q3 | dict(decision=dec3), families=fam)
    (ROOT / "results/stage2/null_summary.json").write_text(json.dumps(out, indent=1))
    print("runs", out["runs"], "errors", len(out["errors"]), "same graphs", out["same_graphs_for_all_detectors"], "versions", out["versions"])
    print(f"{'detector':11} {'Q1 alarm (300)':24} {'Q3 after test (300)':24}")
    for d, v in out["detectors"].items():
        a, b = v["Q1"], v["Q3"]; print(f"{d:11} {a['k']:3}/{a['n']} [{a['lo']:.3f},{a['hi']:.3f}] {a['decision']:13} {b['k']:3}/{b['n']} [{b['lo']:.3f},{b['hi']:.3f}] {b['decision']}")
    for d, v in out["detectors"].items():
        for f, x in v["families"].items():
            print(f"  {d:11} {f:8} alarm {x['alarm']['rate']:.2f} test {x['after_test']['rate']:.2f}" + (f" node {x['after_node_test']['rate']:.2f}" if 'after_node_test' in x else "") + f"  comm {x['communities3']} cov {x['coverage']} lift med {x['max_lift_median']} q90 {x['max_lift_q90']} onmi {x['onmi']} err {x['errors']} s {x['fit_seconds']}")


if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/stage2/null.jsonl")
