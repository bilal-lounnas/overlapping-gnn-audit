"""Feasibility for the stage 5 draft, on spare samples (rep 900 and up) and the Facebook graphs. The seed rule is NOT computed.
Usage: python experiments/stage5/feasibility.py graph|shuffle|fit [graph name] [detector]"""
import json, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("TQDM_DISABLE", "1"); warnings.filterwarnings("ignore"); ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
def get(g):
    from experiments.stage5.samples import sample; from data.load import load
    if g[0].startswith("fb"): E, N, T, _ = load(g[0]); return E, N, T[:, T.sum(0) >= 3]
    return sample(*g)[:3]
def job(a):
    kind, g, det = a; from data.generators import randomise_degrees_fixed; from algorithms.triangle_test import randomise_keep_triangles, bit_adjacency, triangles; from models.detectors import detect; from experiments.stage4.rules import f1
    E, N, T = get(g); E = np.sort(E.astype(np.int64), 1); t = time.time()
    if kind == "graph": z = T.sum(0); d = np.bincount(E.ravel(), minlength=N); return dict(graph=g, N=N, edges=len(E), labels=T.shape[1], size=[int(np.median(z)), int(z.max())], labelled=round(float(T.any(1).mean()), 2), deg=round(float(d.mean()), 1), triangles=int(triangles(bit_adjacency(E, N), E)))
    if kind == "shuffle":
        rng = np.random.default_rng(1); S = set(map(tuple, E.tolist())); q = lambda X: round(1 - len(S & set(map(tuple, np.sort(X, 1).tolist()))) / len(S), 2); X = randomise_degrees_fixed(E, N, rng); o = dict(graph=g, degree_only_moved=q(X), triangles=[int(triangles(bit_adjacency(E, N), E)), int(triangles(bit_adjacency(X, N), X))]); t = time.time()
        try: Y = randomise_keep_triangles(E, N, rng, mult=20); o |= dict(keep_triangles_moved=q(Y), seconds=round(time.time() - t, 1))
        except RuntimeError as e: o |= dict(error=str(e), seconds=round(time.time() - t, 1))
        return o
    K = 50 if N > 200 else 20; st = json.loads((ROOT / "configs/stage4.json").read_text())["detectors"][det]; S = np.asarray(detect(det, E, N, K, None, seed=0, **st)[0], bool); z = S.sum(0); S = S[:, (z >= 3) & (z <= N / 2)]; b = f1(S, T).max(1)
    return dict(graph=g, det=det, K=K, seconds=round(time.time() - t), judged=S.shape[1], size=np.quantile(S.sum(0), [.1, .5, .9]).tolist(), share_f1_50=round(float((b >= .5).mean()), 2), mean_f1=round(float(b.mean()), 2))
if __name__ == "__main__":
    G = [("fb_348",), ("fb_414",), ("fb_686",), ("fb_698",), ("fb_1684",), ("fb_1912",), ("amazon", 900), ("amazon", 901), ("dblp", 900), ("dblp", 901)]
    J = [("graph", g, None) for g in G] + [("shuffle", g, None) for g in G] + [("fit", g, d) for d in ("nocd", "dsfocd", "ucode") for g in G if g[0] in ("fb_1684", "fb_1912", "amazon", "dblp")]
    w = sys.argv[1:]; J = [j for j in J if j[0] == w[0] and (len(w) < 2 or j[1][0] == w[1]) and (len(w) < 3 or j[2] == w[2])]
    for j in J: print(json.dumps(job(j)), flush=True)
