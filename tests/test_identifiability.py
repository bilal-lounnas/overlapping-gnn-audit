import itertools, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from algorithms.identifiability import residual_gram, fractions, select_identifiable
from algorithms.swap_test import swap_test

def graph(N, p, seed):
    r = np.random.default_rng(seed); iu = np.array(list(itertools.combinations(range(N), 2))); E = iu[r.random(len(iu)) < p]
    h = r.random(len(E)) < .2; return E[~h], E[h], r

def test_fraction_matches_dense_regression():
    N = 30; B, _, r = graph(N, .2, 1); S = r.random((N, 4)) < .4; bs = {tuple(e) for e in B.tolist()}
    av = [p for p in itertools.combinations(range(N), 2) if p not in bs]
    D = np.zeros((len(av), N)); I = np.zeros((len(av), 4))
    for i, (u, v) in enumerate(av): D[i, u] = D[i, v] = 1; I[i] = S[u] & S[v]
    f = fractions(*residual_gram(S, B, N), range(4))
    for k in range(4):
        X = np.hstack([D, np.delete(I, k, 1)]); y = I[:, k]; res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        assert abs(res @ res / (y @ y) - f[k]) < 1e-6

def test_complement_is_not_identifiable():
    N = 60; B, C, _ = graph(N, .2, 2); S = np.zeros((N, 2), bool); S[:25, 0] = True; S[25:, 1] = True
    assert fractions(*residual_gram(S, B, N), [0, 1]).max() < 1e-6
    assert (swap_test(C, B, S, 99, 0)["p"] == 1).all()           # statistic is constant on the fiber
    kept, alias, _ = select_identifiable(S, B); assert len(kept) == 1 and len(alias) == 1

def test_three_blocks_identifiable_and_duplicates_dropped():
    N = 90; B, C, _ = graph(N, .2, 3); S = np.zeros((N, 4), bool)
    for k in range(3): S[30 * k:30 * k + 30, k] = True
    S[:29, 3] = True
    kept, alias, f = select_identifiable(S, B); assert len(kept) == 3 and len(alias) == 1 and set(alias) <= {0, 3}

def print_geometry():
    N = 1000; B, _, r = graph(N, .01, 4)
    for ov in (.5, .65, .8, .9, .95):
        S = np.zeros((N, 3), bool); S[:100, 0] = True; a = int(100 * ov); S[:a, 1] = True; S[100:200 - a, 1] = True; S[500:600, 2] = True
        f = fractions(*residual_gram(S, B, N), range(3)); print(f"overlap {ov}: jaccard {a/(200-a):.2f} frac {f[0]:.3f}")
    for q in (.25, .5, .8, .9, .95):
        S = np.zeros((N, 2), bool); S[:100, 0] = True; S[:int(100 * q), 1] = True
        f = fractions(*residual_gram(S, B, N), range(2)); print(f"nested {q}: outer frac {f[0]:.3f} inner frac {f[1]:.3f}")
if __name__ == "__main__": print_geometry()
