"""Stage 5 (draft): a real graph joined to a shuffled twin of itself, so that half of the nodes have no communities.
Usage (design check on spare samples, the seed rule is NOT computed): python experiments/stage5/twins.py graph detector closure"""
import numpy as np


def twin(E, N, rng, closure=0., mix=.1):
    """Nodes 0..N-1: real graph. Nodes N..2N-1: same degrees, edges shuffled (and a share 'closure' replaced by
    triangle-closing ones). Then a share 'mix' of each half's edges is re-paired across the halves, keeping degrees."""
    from data.generators import randomise_degrees_fixed, close_triangles
    A = np.sort(np.asarray(E, np.int64), 1); B = randomise_degrees_fixed(A, N, rng)
    if closure: B = np.sort(close_triangles(B, N, closure, rng), 1)
    A, B = A[rng.permutation(len(A))], B[rng.permutation(len(B))] + N; k = int(mix * len(A)); X, i, j = set(), 0, 0; ka, kb = [], []
    while i < k:
        (a, b), (c, d) = A[i], B[i]
        if rng.random() < .5: c, d = d, c
        if (a, c) in X or (b, d) in X: ka.append(A[i]); kb.append(B[i])             # pair skipped: both edges stay
        else: X |= {(int(a), int(c)), (int(b), int(d))}
        i += 1
    return np.concatenate([A[k:], B[k:], np.array(ka + kb, np.int64).reshape(-1, 2), np.array(sorted(X), np.int64)]), 2 * N


def kinds(S, L, N, f1_min=.5, share=.8):
    """S: cover of the twin graph, L: labels of the real half. false: at least 80% of members in the shuffled half;
    real: F1 of at least 0.5 with a label; anything else is in between."""
    from experiments.stage4.rules import f1
    F = f1(S, np.r_[L, np.zeros_like(L)]); f = S[N:].sum(0) / S.sum(0) >= share; r = ~f & (F.max(1) >= f1_min); return r, f, F


if __name__ == "__main__":
    import json, os, pathlib, sys, time
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
    ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from models.detectors import detect; from experiments.stage5.samples import sample; from data.load import load; from experiments.stage4.rules import f1
    g, det, cl = sys.argv[1], sys.argv[2], float(sys.argv[3])
    if g.startswith("fb"): E, N, L, _ = load(g); L = L[:, L.sum(0) >= 3]
    else: E, N, L, _ = sample(g, 900)
    W, M = twin(E, N, np.random.default_rng(9), cl); d = np.bincount(W.ravel(), minlength=M); assert len(np.unique(np.sort(W, 1), axis=0)) == len(W) == 2 * len(E) and (W[:, 0] != W[:, 1]).all() and (cl or (d[:N] == d[N:]).all())
    t = time.time(); S = np.asarray(detect(det, W, M, 50 if M > 400 else 20, None, seed=0, **json.loads((ROOT / "configs/stage4.json").read_text())["detectors"][det])[0], bool); z = S.sum(0); S = S[:, (z >= 3) & (z <= M / 2)]; r, f, F = kinds(S, L, N)
    print(json.dumps(dict(graph=g, det=det, closure=cl, N=M, edges=len(W), cross=round(float(((W < N).sum(1) == 1).mean()), 2), judged=S.shape[1], real=int(r.sum()), false=int(f.sum()), between=int((~r & ~f).sum()), labels_found=int((F[r].max(0) >= .5).sum()) if r.any() else 0, labels=L.shape[1], seconds=round(time.time() - t))))
