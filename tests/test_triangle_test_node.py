"""The per-node triangle test checked by enumeration on tiny graphs. These test examples; they are not a proof."""
import itertools, pathlib, sys
import numpy as np
from scipy.stats import binom
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from algorithms.triangle_test import bit_adjacency
from algorithms.triangle_test_node import _walk_node, node_triangles
from algorithms.swap_test import pack_masks
from tests.test_swap_test import instance, fiber, components


def tv(G, N):
    M = np.zeros((N, N), int)
    for a, b in G: M[a, b] = M[b, a] = 1
    return np.diag(M @ M @ M) // 2


def kernel(F, D, lam, M):
    """Watched chain from the definition: Metropolis steps with weight exp(-lam D), excursions of at most M steps outside."""
    ix = {x: i for i, x in enumerate(F)}; P = np.zeros((len(F),) * 2)
    for x in F:
        pairs = list(itertools.combinations(sorted(x), 2)); i = ix[x]
        for (a, b), (c, d) in pairs:
            for new in (((a, d), (c, b)), ((a, c), (d, b))):
                y = None
                if all(u != v for u, v in new):
                    new = [tuple(sorted(e)) for e in new]; rest = x - {(a, b), (c, d)}
                    if new[0] != new[1] and not (set(new) & rest): y = frozenset(rest | set(new))
                w = .5 / len(pairs)
                if y in ix: j = ix[y]; up = D[j] - D[i]; q = 1. if up <= 0 else np.exp(-lam * up); P[i, j] += w * q; P[i, i] += w * (1 - q)
                else: P[i, i] += w
    o, f = np.where(D == 0)[0], np.where(D > 0)[0]; Q = P[np.ix_(o, o)].copy(); X = P[np.ix_(o, f)]
    for _ in range(M - 1): Q += X @ P[np.ix_(f, o)]; X = X @ P[np.ix_(f, f)]
    return Q + np.diag(1 - Q.sum(1))


def case(seed, m=6):
    N, B, C, S = instance(seed, nb=3 + seed % 4, m=m, K=2); big = fiber(N, B, C, S, [1]); t0 = tv(set(C) | set(B), N)
    return N, B, C, S, big, np.array([abs(tv(x | set(B), N) - t0).sum() for x in big])


def test_symmetric_and_exact_levels():
    used = reducible = 0; worst = 0.
    for seed in range(400):
        N, B, C, S, big, D = case(seed); F = [x for x, d in zip(big, D) if d == 0]
        if len(F) < 2 or not D.any(): continue
        T = np.array([sum(S[a, 0] and S[b, 0] for a, b in x) for x in F])
        if T.std() == 0: continue
        used += 1
        for lam, M in ((np.inf, 1), (.3, 2), (.3, 10), (1., 10)):
            P = kernel(big, D, lam, M); assert np.allclose(P, P.T, atol=1e-10) and (P > -1e-12).all(); reducible += components(np.where(P > 1e-13, P, 0)) > 1
            for L in (1, 5):
                PL = np.linalg.matrix_power(P, L)
                for eta in (0., -1.):
                    mu = np.exp(eta * T); mu /= mu.sum(); ge = np.stack([PL[:, T >= x].sum(1) for x in T])
                    for R in (4, 19):
                        for k in range(1, R + 2): lvl = (mu[:, None] * PL * binom.cdf(k - 1, R, np.clip(ge, 0, 1))).sum(); worst = max(worst, lvl * (R + 1) / k); assert lvl <= k / (R + 1) + 1e-9, (seed, lam, L, eta, R, k, lvl)
    print("fibers", used, "reducible cases", reducible, "largest level/bound", worst); assert used >= 20 and reducible >= 3


def test_implementation_matches_enumeration():
    done = 0
    for seed in range(400):
        N, B, C, S, big, D = case(seed); F = [x for x, d in zip(big, D) if d == 0]
        if len(F) < 4 or not D.any(): continue
        done += 1; ix = {x: i for i, x in enumerate(F)}; E0 = np.array(C, np.int64); A0 = bit_adjacency(np.array(B + C, np.int64), N); assert (node_triangles(A0, np.array(B + C, np.int64)) == tv(set(B + C), N)).all()
        for lam, M in ((np.inf, 1), (.3, 4)):
            Q = np.linalg.matrix_power(kernel(big, D, lam, M), 3); cnt = np.zeros(len(F)); n = 20000
            for _ in range(n): E, A = E0.copy(), A0.copy(); _walk_node(E, A, pack_masks(S), np.array([2], np.uint64), 3, lam, M); cnt[ix[frozenset(tuple(sorted(map(int, e))) for e in E)]] += 1
            assert np.abs(cnt / n - Q[ix[frozenset(C)]]).max() < .015
        if done == 4: break
    assert done == 4


def test_invariants_large():
    r = np.random.default_rng(0); N, K = 200, 70; iu = np.array(list(itertools.combinations(range(N), 2))); E = iu[r.random(len(iu)) < .05].astype(np.int64); h = r.random(len(E)) < .3; B, C = E[~h], E[h]; S = r.random((N, K)) < .05
    cnt = lambda X: (S[X[:, 0]] & S[X[:, 1]]).sum(0); k = lambda Y: {tuple(sorted(e)) for e in Y.tolist()}; keep = np.full(2, ~np.uint64(0)); keep[1] &= ~(np.uint64(1) << np.uint64(2)); o = np.arange(K) != 66
    for lam, M in ((np.inf, 1), (.3, 30)):
        X, A = C.copy(), bit_adjacency(E, N); _walk_node(X, A, pack_masks(S), keep, 50000, lam, M); G = np.concatenate([B, X])
        assert k(X) != k(C) and len(k(X)) == len(C) and not k(X) & k(B) and (cnt(X)[o] == cnt(C)[o]).all() and (np.bincount(X.ravel(), minlength=N) == np.bincount(C.ravel(), minlength=N)).all()
        assert (A == bit_adjacency(G, N)).all() and (tv(k(G), N) == tv(k(E), N)).all() and (node_triangles(A, G) == tv(k(G), N)).all()
