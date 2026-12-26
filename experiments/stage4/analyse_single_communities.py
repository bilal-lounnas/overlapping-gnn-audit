"""Decision rule of docs/19_stage4_protocol.md, sections 5-7. Usage: python experiments/stage4/analyse_single_communities.py [file]"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from algorithms.multiple_testing import step_up
from evaluation.signals import auc_matrix
PVAL, TUNED = ("T", "R3", "R6", "R8", "R9"), ("R1", "R2", "R4", "R5"); PART = dict(T="split", R1="split", R2="split", R3="split", R4="split", R5="all", R6="all", R7="oslom", R8="all", R9="all"); NOT_DECIDING = ("R9",)


def cutoff(M, level):
    """Smallest c such that at most a share 'level' of the null graphs has a value above c (accept if value > c)."""
    M = np.sort(np.asarray(M, float))[::-1]; return float(M[int(level * len(M))])


def accept(rule, x, cut, alpha):
    if rule == "R7": return np.ones(len(x["size"]), bool)
    v = x[rule]
    if not len(v): return np.zeros(0, bool)
    if rule in TUNED: return np.array(v) > cut[rule]
    out = np.zeros(len(v), bool); i = [j for j, p in enumerate(v) if p is not None]                 # T: only identifiable communities are tested
    if i: out[i] = step_up(np.array([v[j] for j in i], float), alpha)
    return out


def types(x, cfg, limit=None):
    e, f = np.array(x["excess"]), (np.array(x["f1"], float) if x["size"] else np.zeros((0, 6))); real = f.max(1) >= cfg["real_f1"] if f.size else np.zeros(len(e), bool); return real, ~real & (e <= (limit or cfg["empty_excess"])), f


def per_graph(rule, x, cut, cfg):
    a = accept(rule, x, cut, cfg["alpha"]); real, empty, f = types(x, cfg); strict = types(x, cfg, cfg["empty_excess_strict"])[1]; mid = ~real & ~empty; n = lambda e: float((a & e).sum() / max(1, (a & (e | real)).sum()))
    hit = (f[a] >= cfg["real_f1"]).any(0) if a.any() and f.size else np.zeros(6, bool)
    return dict(fdr=n(empty), fdr_strict=n(strict), fdr_all_false=n(~real), recovery=float(hit.mean()), hit=hit.tolist(), accepted=int(a.sum()), mid_accepted=int((a & mid).sum()), mid=int(mid.sum()), empty=int(empty.sum()), empty_accepted=int((a & empty).sum()), real=int(real.sum()))


def outcome(T, O, cfg, R6="R6"):
    """T and O[rule]: dict(fdr_upper, recovery, diff, diff_lower), diff = recovery of T minus recovery of the rule on the same graphs."""
    lim = cfg["fdr_limit"]; keep = [r for r, o in O.items() if r not in NOT_DECIDING and o["fdr_upper"] <= lim and o["diff"] <= cfg["margin"] + 1e-12]
    if T["fdr_upper"] > lim or any(r != R6 for r in keep): return "C", keep
    if keep: return "B", keep
    return ("A" if all(o["diff_lower"] > 0 for r, o in O.items() if r not in NOT_DECIDING and o["fdr_upper"] <= lim) else "D"), keep


def summary(R, cfg, det, st, seed=1):
    tune = {(r["part"], r["rep"]): r for r in R if r["set"] == "tune" and r["detector"] == det}; X = {(r["part"], r["rep"]): r for r in R if r["set"] == st and r["detector"] == det}; rng = np.random.default_rng(seed); out = {}
    nul = [tune[k] for k in sorted(tune) if k[0] == "rules"]; cut = {k: cutoff([max(r[PART[k]][k], default=-1e18) for r in nul], cfg["tuned_level"]) for k in TUNED}
    for k, (p, q) in {"T": ("rules", "split"), **{r: ("qs" if r == "R6" else "rules", PART[r]) for r in PART if r != "T"}}.items():
        G = [r for (a, _), r in sorted(X.items()) if a == p]; N0 = [r for (a, _), r in sorted(tune.items()) if a == p]
        if not G: continue
        eff = np.array([r["effect"] for r in G]); V = [per_graph(k, r[q], cut, cfg) for r in G]; ref = [per_graph("T", X["rules", r["rep"]]["split"], cut, cfg) for r in G]; fd, rc, tr = (np.array(z) for z in ([v["fdr"] for v in V], [v["recovery"] for v in V], [v["recovery"] for v in ref]))
        W = np.zeros((cfg["bootstrap"], len(G)))
        for e in np.unique(eff): i = np.where(eff == e)[0]; W[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), cfg["bootstrap"])
        W /= len(G); ci = lambda z: np.quantile(W @ z, [.025, .975]).round(4).tolist(); o = dict(graphs=len(G), fdr=round(float(fd.mean()), 4), fdr_interval=ci(fd), fdr_upper=ci(fd)[1], recovery=round(float(rc.mean()), 4), recovery_interval=ci(rc), diff=float((tr - rc).mean()), diff_interval=ci(tr - rc), diff_lower=ci(tr - rc)[0])
        o |= dict(per_effect={str(e): dict(fdr=round(float(fd[eff == e].mean()), 3), recovery=round(float(rc[eff == e].mean()), 3)) for e in np.unique(eff)}, recovery_by_size={z: round(float(np.mean([v["hit"][i] for v in V for i in j])), 3) for z, j in ((30, (0, 1)), (60, (2, 3)), (100, (4, 5)))}, fdr_strict=round(float(np.mean([v["fdr_strict"] for v in V])), 4), fdr_all_false=round(float(np.mean([v["fdr_all_false"] for v in V])), 4), mid_accepted=round(sum(v["mid_accepted"] for v in V) / max(1, sum(v["mid"] for v in V)), 3), empty_accepted=round(sum(v["empty_accepted"] for v in V) / max(1, sum(v["empty"] for v in V)), 4), counts={c: sum(v[c] for v in V) for c in ("real", "empty", "mid", "accepted")}, cutoff=cut.get(k))
        if k != "R7":
            S = [(1. if v is None else v) * (-1 if k in PVAL else 1) for r in G for v in r[q][k]]; re, em = (np.concatenate([types(r[q], cfg)[j] for r in G]).astype(bool) for j in (0, 1)); o["auc"] = round(float(auc_matrix(np.array(S)[re], np.array(S)[em]).mean()), 4) if re.any() and em.any() else None
        o["null_alarm"] = round(float(np.mean([bool(accept(k, r[q], cut, cfg["alpha"]).any()) for r in N0])), 3) if N0 else None; out[k] = o
    return out


def main(path):
    cfg = json.loads((ROOT / "configs/stage4.json").read_text()); R = [json.loads(l) for l in open(path)]; g, c = {}, {}
    for r in R: g.setdefault((r["set"], r["rep"]), set()).add((r["graph_hash"], r["split_hash"])); c.setdefault((r["set"], r["rep"], r["detector"]), set()).add(r["cover_hash"])
    out = dict(runs=len(R), versions=sorted({(r["config_hash"], r["code_version"]) for r in R}), same_graphs=all(len(v) == 1 for v in g.values()), same_covers=all(len(v) == 1 for v in c.values())); print(out)
    for st in ("main", "tri"):
        for d in cfg["detectors"]:
            s = summary(R, cfg, d, st); v, keep = outcome(s["T"], {k: o for k, o in s.items() if k != "T"}, cfg) if st == "main" else ("no verdict", []); out[f"{st}/{d}"] = dict(outcome=v, keeps_up=keep, rules=s); print(f"\n{st} {d}: outcome {v} {keep}")
            for k, o in s.items(): print(f"  {k:3} FDR {o['fdr']:.3f} {o['fdr_interval']} recovery {o['recovery']:.3f} {o['recovery_interval']} T-rule {o['diff_interval']} AUC {o.get('auc')} null {o['null_alarm']} mid {o['mid_accepted']}")
    if path == ROOT / "results/stage4/runs.jsonl": (ROOT / "results/stage4/summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/stage4/runs.jsonl")
