"""Design check for stage 4, on spare graphs (numbers 900 and up). Does NOT run our test or any rival's verdict against the truth.
Reports only: how many reported communities are empty, real or in between; what OSLOM does to supplied groups.
Usage: python experiments/stage4/design_check.py [effects, default 1.5 2 3]
"""
import os, pathlib, sys, tempfile, subprocess, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("TQDM_DISABLE", "1"); warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from concurrent.futures import ProcessPoolExecutor
import numpy as np, json


def graph(eta, rep, closure=0., N=1000, deg=10, sizes=(30, 30, 60, 60, 100, 100), overlap=.1):
    """Six planted communities on part of the nodes. Each later community takes 10% of its members from earlier ones."""
    from data import generators as g; rng = np.random.default_rng([20261229, int(10 * eta), rep]); th = g.degree_parameters(N, "cm", rng); T = np.zeros((N, len(sizes)), bool); free = rng.permutation(N).tolist()
    for j, z in enumerate(sizes):
        old = np.where(T.any(1))[0]; k = int(overlap * z) if len(old) else 0
        if k: T[rng.choice(old, k, False), j] = True
        T[[free.pop() for _ in range(z - k)], j] = True
    E = g.logit_graph(N, deg, th, T, [eta] * T.shape[1], rng); lw = np.log(th)[:, None] + np.log(th) + eta * (T.astype(float) @ T.T); lo, hi = -25., 10.; iu = np.triu_indices(N, 1)
    for _ in range(45): c = (lo + hi) / 2; lo, hi = (c, hi) if (1 / (1 + np.exp(-(c + lw[iu])))).sum() < deg * N / 2 else (lo, c)
    P = 1 / (1 + np.exp(-(c + lw))); np.fill_diagonal(P, 0); return (g.close_triangles(E, N, closure, rng) if closure else E), T, P


def degrees_only(P, it=400):
    """Edge probabilities of the logistic degree-only model with the same expected degrees as P."""
    k = P.sum(1); x = k / np.sqrt(k.sum())
    for _ in range(it): D = x / (1 + np.outer(x, x)); np.fill_diagonal(D, 0); x = k / D.sum(1)
    Q = np.outer(x, x); Q = Q / (1 + Q); np.fill_diagonal(Q, 0); assert np.abs(Q.sum(1) - k).max() < 1e-3; return Q


def classify(S, T, P, Q):
    S = S.astype(float); ex = np.einsum("ik,ik->k", S, P @ S) / np.einsum("ik,ik->k", S, Q @ S); I = S.T @ T; f1 = (2 * I / (S.sum(0)[:, None] + T.sum(0))).max(1); return ex, f1, np.where(f1 >= .5, "real", np.where(ex <= 1.05, "empty", "between"))


def run(a):
    eta, rep, det = a; from models.detectors import detect, TP; from algorithms.splitting import split_edges; cfg = json.loads((ROOT / "configs/stage3.json").read_text()); E, T, P = graph(eta, rep); N = len(T); B, _ = split_edges(E, .2, np.random.default_rng(rep)); t = time.time()
    S = np.asarray(detect(det, B, N, 20, None, seed=rep, **cfg["detectors"][det])[0], bool); fit = time.time() - t; z = S.sum(0); S = S[:, (z >= 3) & (z <= N / 2)]; ex, f1, c = classify(S, T, P, degrees_only(P)) if S.shape[1] else ([], np.zeros(0), np.array([]))
    I = S.T.astype(float) @ T; F = 2 * I / np.maximum(S.sum(0)[:, None] + T.sum(0), 1); t = time.time()
    with tempfile.TemporaryDirectory() as d:
        np.savetxt(os.path.join(d, "n.dat"), E, fmt="%d"); open(os.path.join(d, "h.dat"), "w").write("".join(" ".join(map(str, np.where(s)[0])) + "\n" for s in S.T)); r = subprocess.run([str(TP / "oslom_build/oslom_undir.exe"), "-f", "n.dat", "-uw", "-seed", "1", "-hint", "h.dat", "-r", "0", "-hr", "0", "-singlet"], cwd=d, capture_output=True, text=True, timeout=600)
        p = os.path.join(d, "n.dat_oslo_files", "tp"); L = open(p).read().splitlines() if os.path.exists(p) else []; M = [set(map(int, L[i + 1].split())) for i, l in enumerate(L) if l.startswith("#module")]
    G = [set(np.where(s)[0].tolist()) for s in S.T]; j = [max((len(g & m) / len(g | m) for m in M), default=0) for g in G]
    return dict(det=det, eta=eta, groups=len(c), **{k: int((c == k).sum()) for k in ("empty", "between", "real")}, planted_found=int((F.max(0) >= .5).sum()) if S.shape[1] else 0, planted_excess=round(float(np.min(classify(T, T, P, degrees_only(P))[0])), 2), excess=np.round(np.sort(ex), 2).tolist(), fit_s=round(fit), oslom_modules=len(M), oslom_same=int(sum(x > .99 for x in j)), oslom_near=int(sum(x > .5 for x in j)), oslom_s=round(time.time() - t, 1), code=r.returncode)


if __name__ == "__main__":
    J = [(e, 900 + r, d) for d in ("nocd", "dsfocd", "ucode") for e in (tuple(map(float, sys.argv[1:])) or (1.5, 2., 3.)) for r in range(2)]
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(run, J))
    for r in R: print(json.dumps(r))
