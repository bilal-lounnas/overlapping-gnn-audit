"""PILOT (master 778001): how far does the per-node walk move, how fast, and has it settled? Looks at mixing only, never at false alarms."""
import pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.triangle_gate import make
from algorithms.splitting import split_edges
from algorithms.swap_test import pack_masks
from algorithms.triangle_test import bit_adjacency
from algorithms.triangle_test_node import _walk_node, node_triangles
import algorithms.triangle_test as tt
key = lambda X: {tuple(sorted(e)) for e in X.tolist()}
def one(a):
    cl, lam, ex, mult = a; out = []
    for rep in range(3):
        rng = np.random.default_rng([778001, rep]); N = 500; E, _, _ = make(dict(deg=10, closure=cl), N, rng); B, C = split_edges(E, .2, rng); C = C.astype(np.int64)
        A = bit_adjacency(E, N); M = np.zeros((N, N), int); M[E[:, 0], E[:, 1]] = M[E[:, 1], E[:, 0]] = 1; inT = (M @ M)[C[:, 0], C[:, 1]] > 0
        X, AX = C.copy(), A.copy(); tt._seed(rep); _walk_node(X, AX, np.zeros((N, 1), np.uint64), np.zeros(1, np.uint64), 10, lam, ex); X, AX = C.copy(), A.copy()
        t = time.time(); acc, st, back, und = _walk_node(X, AX, np.zeros((N, 1), np.uint64), np.zeros(1, np.uint64), mult * len(C), lam, ex); t = time.time() - t
        assert (node_triangles(AX, np.concatenate([B, X])) == node_triangles(A, E)).all(); k = key(X); gone = np.array([tuple(sorted(e)) not in k for e in C.tolist()])
        out.append([gone[~inT].mean() if (~inT).any() else 0, gone[inT].mean(), inT.mean(), mult * len(C) / st, back / (mult * len(C)), t])
    return a, np.mean(out, 0)
if __name__ == "__main__":
    jobs = [(cl, l, ex, m) for cl in (0., .25, .5) for l, ex in ((np.inf, 1), (.3, 100), (.3, 1000), (.5, 100), (.5, 1000), (1., 100), (1., 1000)) for m in (64, 1024)]
    print("closure lam excursion mult | moved(no tri) moved(in tri) share(in tri) return_rate returned/visit seconds/walk")
    with ProcessPoolExecutor(5) as p:
        for a, r in p.map(one, jobs): print(*a, "|", *np.round(r, 4), flush=True)
