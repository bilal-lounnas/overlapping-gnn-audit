"""EXPLORATORY, written after the NOCD comparison results. Not part of the frozen protocol.
A: candidates kept by the identifiability rule: certified or not, by size and agreement with the labels (best F1).
B: the label communities themselves given to the test (they do not depend on the hidden edges), so a rejection is not NOCD's fault.
C: independent recomputation of the four primary ONMI contrasts from the saved covers."""
import json, os, pathlib, sys
os.environ["OMP_NUM_THREADS"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/exploratory"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from data.load import load
from evaluation.metrics import onmi
from experiments.nocd_comparison import test_family
from algorithms.splitting import split_edges
cfg = json.loads((ROOT / "configs/nocd_comparison.json").read_text())
def bestf1(S, T): S, T = S.astype(float), T.astype(float); return (2 * S.T @ T / (S.sum(0)[:, None] + T.sum(0)[None])).max(1)
def one(a):
    n, rep = a; E, N, T, _ = load(n); z = np.load(ROOT / f"results/nocd_comparison/covers/{n}_{rep}.npz"); g = lambda k: np.unpackbits(z[k], axis=0, count=N).astype(bool)
    S, R = g("2i_identifiable_only"), g("3_nocd_test"); rk = {R[:, j].tobytes() for j in range(R.shape[1])}; f = bestf1(S, T); rows = [(n, int(S[:, j].sum()), S[:, j].tobytes() in rk, float(f[j])) for j in range(S.shape[1])]
    c = {k: onmi(g(v), T) if g(v).any() else 0. for k, v in {"1h": "1h_heldout_K_all", "2": "2_nocd_B", "2h": "2h_heldout_K", "2i": "2i_identifiable_only", "3": "3_nocd_test", "7": "7_nocd_test_refit"}.items()}
    lab = []
    if n.startswith("fb"):
        B, C = split_edges(E, cfg["eps"], np.random.default_rng([1000 + rep, N])); i, k, _ = test_family(T, B, C, N, cfg, 9000 + rep)
        lab = [(n, int(T[:, j].sum()), j in set(i), j in set(k)) for j in range(T.shape[1])]
    return n, rows, c, lab
if __name__ == "__main__":
    jobs = [(n, r) for n, (_, k) in cfg["real"].items() for r in range(k)]
    with ProcessPoolExecutor(5) as ex: res = list(ex.map(one, jobs))
    A = [x for r in res for x in r[1]]; L = [x for r in res for x in r[3]]; names = list(cfg["real"]); out = {}
    print("A graph: certified n, median size, mean best F1 | rejected n, median size, mean best F1, share with F1>=.5")
    for n in names:
        c = [(s, f) for m, s, k, f in A if m == n and k]; r = [(s, f) for m, s, k, f in A if m == n and not k]; c, r = np.array(c), np.array(r); print(n, len(c), np.median(c[:, 0]), c[:, 1].mean().round(3), "|", len(r), np.median(r[:, 0]), r[:, 1].mean().round(3), (r[:, 1] >= .5).mean().round(2))
    print("A by size, ego-nets: size range, n, certified share, mean F1 certified, mean F1 rejected")
    for lo, hi in ((3, 10), (10, 20), (20, 40), (40, 10**6)):
        q = [(k, f) for m, s, k, f in A if m[:2] == "fb" and lo <= s < hi]; print(lo, hi, len(q), round(np.mean([k for k, _ in q]), 2), round(np.mean([f for k, f in q if k] or [np.nan]), 3), round(np.mean([f for k, f in q if not k] or [np.nan]), 3))
    print("B labels: graph, labels, size<3, identifiable share, certified share of all labels")
    for n in names[:]:
        q = [x for x in L if x[0] == n]
        if q: K = len(q) / 10; print(n, K, sum(x[1] < 3 for x in q) / 10, round(np.mean([x[2] for x in q]), 2), round(np.mean([x[3] for x in q]), 2))
    for lo, hi in ((3, 10), (10, 20), (20, 40), (40, 10**6)): q = [x for x in L if lo <= x[1] < hi]; print("B size", lo, hi, len(q) // 10, "identifiable", round(np.mean([x[2] for x in q]), 2), "certified", round(np.mean([x[3] for x in q]), 2))
    for a, b in (("3", "2i"), ("3", "2"), ("3", "2h"), ("7", "1h")): print("C", a, "-", b, [round(float(np.mean([r[2][a] - r[2][b] for r in res if r[0] == n])), 3) for n in names])
    OUT.mkdir(exist_ok=True); (OUT / "why_rejected.json").write_text(json.dumps(dict(candidates=A, labels=L)))
