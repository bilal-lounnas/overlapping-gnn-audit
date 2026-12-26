"""Statement 9 checked by enumeration on tiny graphs. These test examples; they are not a proof."""
import itertools, pathlib, sys
import numpy as np
from scipy.stats import binom
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from algorithms.triangle_test import triangle_test, _walk_tri, bit_adjacency, triangles, randomise_keep_triangles
from algorithms.swap_test import pack_masks
from tests.test_swap_test import instance, fiber, components

tri = lambda G: sum(all(tuple(sorted(e)) in G for e in itertools.combinations(x, 2)) for x in itertools.combinations(range(7), 3))


def metropolis(F, t, t0, lam):
    """Kernel on the larger space, from the definition and independent of the implementation."""
    ix = {x: i for i, x in enumerate(F)}; P = np.zeros((len(F),) * 2)
    for x in F:
        pairs = list(itertools.combinations(sorted(x), 2)); i = ix[x]
        for (a, b), (c, d) in pairs:
            for new in (((a, d), (c, b)), ((a, c), (d, b))):
                y = None
                if all(u != v for u, v in new):
                    new = [tuple(sorted(e)) for e in new]; rest = x - {(a, b), (c, d)}
                    if new[0] != new[1] and not (set(new) & rest): y = frozenset(rest | set(new))
                w = 0.5 / len(pairs)
                if y in ix:
                    j = ix[y]; up = abs(t[j] - t0) - abs(t[i] - t0); q = 1. if up <= 0 else np.exp(-lam * up); P[i, j] += w * q; P[i, i] += w * (1 - q)
                else: P[i, i] += w
    return P


def trace(P, on):
    """Chain watched only at states with t = t0."""
    o, f = np.where(on)[0], np.where(~on)[0]
    if not len(f): return P
    # only outside states that can return matter; the chain starts on the fiber, so solve by least squares on reachable ones
    reach = np.zeros(len(P), bool); st = list(o)
    while st:
        for j in np.where((P[st.pop()] > 0) & ~reach)[0]: reach[j] = True; st.append(j)
    f = np.array([i for i in f if reach[i]], int)
    if not len(f): return P[np.ix_(o, o)]
    return P[np.ix_(o, o)] + P[np.ix_(o, f)] @ np.linalg.solve(np.eye(len(f)) - P[np.ix_(f, f)], P[np.ix_(f, o)])


def test_trace_chain_symmetric_and_exact_levels():
    used = reducible = 0; worst = 0.
    for seed in range(140):
        N, B, C, S = instance(seed, nb=3 + seed % 4, m=6, K=2); big = fiber(N, B, C, S, [1]); B_ = set(B); t = np.array([tri(x | B_) for x in big]); t0 = tri(set(C) | B_); on = t == t0
        F = [x for x, k in zip(big, on) if k]
        if len(F) < 3 or not (t != t0).any(): continue
        T = np.array([sum(S[a, 0] and S[b, 0] for a, b in x) for x in F])
        if T.std() == 0: continue
        used += 1
        for lam in (.3, 1., np.inf):
            P = trace(metropolis(big, t, t0, lam), on); assert np.allclose(P, P.T, atol=1e-10) and np.allclose(P.sum(1), 1); reducible += components(np.where(P > 1e-13, P, 0)) > 1
            for L in (1, 5):
                PL = np.linalg.matrix_power(P, L)
                for eta in (0., -1.):
                    mu = np.exp(eta * T); mu /= mu.sum()
                    for R in (4, 19):
                        ge = np.stack([PL[:, T >= x].sum(1) for x in T])
                        for m in range(1, R + 2):
                            lvl = (mu[:, None] * PL * binom.cdf(m - 1, R, np.clip(ge, 0, 1))).sum(); worst = max(worst, lvl * (R + 1) / m); assert lvl <= m / (R + 1) + 1e-9, (seed, lam, L, eta, R, m, lvl)
    print("fibers", used, "reducible cases", reducible, "largest level/bound", worst); assert used >= 25 and reducible >= 3


def test_conditional_law_with_triangle_dependence():
    """P(A) proportional to exp(degrees + communities + tau * triangles): C is uniform on the fiber up to exp(eta_k T_k)."""
    r = np.random.default_rng(3); N, eps = 5, .3; P = list(itertools.combinations(range(N), 2)); S = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 0]], bool).T; a = r.normal(size=N); tau = 1.3; nt = 0
    for eta0 in (0., -.8):
        B = {P[0], P[4]}; av = [e for e in P if e not in B]; law = {}
        for n in range(len(av) + 1):
            for G in itertools.combinations(av, n):
                A = B | set(G); T = [sum(S[u, k] and S[v, k] for u, v in G) for k in (0, 1)]; TA = [sum(S[u, k] and S[v, k] for u, v in A) for k in (0, 1)]
                w = np.exp(sum(a[u] + a[v] for u, v in A) + eta0 * TA[0] + .9 * TA[1] + tau * tri(A)) * eps ** n * (1 - eps) ** len(B)
                law.setdefault((tuple(np.bincount(np.array(G, int).ravel(), minlength=N)), T[1], tri(A)), []).append(w / np.exp(eta0 * T[0]))
        for x in law.values(): assert np.allclose(x, x[0], rtol=1e-9); nt += len(x) > 1
    assert nt > 10


def test_implementation_matches_enumeration():
    done = 0
    for seed in range(60):
        N, B, C, S = instance(seed, nb=4); big = fiber(N, B, C, S, [1]); t = np.array([tri(x | set(B)) for x in big]); t0 = tri(set(C) | set(B)); on = t == t0; F = [x for x, k in zip(big, on) if k]
        if len(F) < 6 or on.all(): continue
        done += 1; ix = {x: i for i, x in enumerate(F)}; E0 = np.array(C, np.int64); A0 = bit_adjacency(np.array(B + C, np.int64), N); assert triangles(A0, np.array(B + C, np.int64)) == t0
        for lam in (.7, np.inf):
            Q = np.linalg.matrix_power(trace(metropolis(big, t, t0, lam), on), 3); cnt = np.zeros(len(F)); n = 20000
            for _ in range(n):
                E, A = E0.copy(), A0.copy(); _walk_tri(E, A, pack_masks(S), np.array([2], np.uint64), 3, lam, 10**7); cnt[ix[frozenset(tuple(sorted(map(int, e))) for e in E)]] += 1
            assert np.abs(cnt / n - Q[ix[frozenset(C)]]).max() < .015
        if done == 4: break
    assert done == 4


def test_invariants_large():
    r = np.random.default_rng(0); N, K = 200, 70; iu = np.array(list(itertools.combinations(range(N), 2))); E = iu[r.random(len(iu)) < .08].astype(np.int64); h = r.random(len(E)) < .3; B, C = E[~h], E[h]
    S = r.random((N, K)) < .1; cnt = lambda X: (S[X[:, 0]] & S[X[:, 1]]).sum(0); X, A = C.copy(), bit_adjacency(E, N); keep = np.full(2, ~np.uint64(0)); keep[1] &= ~(np.uint64(1) << np.uint64(2))
    acc, st = _walk_tri(X, A, pack_masks(S), keep, 50000, 1., 10**9); o = np.arange(K) != 66; full = np.concatenate([B, X]); k = lambda Y: {tuple(sorted(e)) for e in Y.tolist()}
    assert acc > 0 and st >= 50000 and (cnt(X)[o] == cnt(C)[o]).all() and (np.bincount(X.ravel(), minlength=N) == np.bincount(C.ravel(), minlength=N)).all() and len(k(X)) == len(C) and not k(X) & k(B) and k(X) != k(C)
    assert (A == bit_adjacency(full, N)).all() and triangles(A, full) == triangles(bit_adjacency(E, N), E)
    M = np.zeros((N, N)); M[E[:, 0], E[:, 1]] = M[E[:, 1], E[:, 0]] = 1; assert round(np.trace(M @ M @ M) / 6) == triangles(A, full)
    Y = randomise_keep_triangles(E, N, r, 20); assert triangles(bit_adjacency(Y, N), Y) == triangles(A, full) and k(Y) != k(E)
