"""Exact checks by enumeration on tiny graphs. These test the statements on examples; they are not proofs."""
import itertools, pathlib, sys
import numpy as np, pytest
from scipy.stats import binom
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from algorithms.swap_test import swap_test, neighbour_lists, pack_masks, _walk
from algorithms.multiple_testing import step_up, chains_needed


def instance(seed, N=7, m=6, nb=2, K=2):
    r = np.random.default_rng(seed); P = list(itertools.combinations(range(N), 2)); r.shuffle(P)
    P = [tuple(sorted(map(int, p))) for p in P]
    B, C = P[:nb], P[nb:nb + m]; S = np.zeros((N, K), bool)
    for k in range(K): S[r.choice(N, 4, False), k] = True
    return N, B, C, S


def fiber(N, B, C, S, cond):
    av = [p for p in itertools.combinations(range(N), 2) if p not in set(B)]
    key = lambda G: (tuple(np.bincount(np.array(G).ravel(), minlength=N)), tuple(sum(S[a, j] and S[b, j] for a, b in G) for j in cond))
    k0 = key(C); return [frozenset(G) for G in itertools.combinations(av, len(C)) if key(G) == k0]


def kernel(F):
    """Transition matrix written independently of the implementation, from the definition."""
    ix = {x: i for i, x in enumerate(F)}; P = np.zeros((len(F),) * 2)
    for x in F:
        pairs = list(itertools.combinations(sorted(x), 2))
        for (a, b), (c, d) in pairs:
            for new in (((a, d), (c, b)), ((a, c), (d, b))):
                y = None
                if all(u != v for u, v in new):
                    new = [tuple(sorted(e)) for e in new]; rest = x - {(a, b), (c, d)}
                    if new[0] != new[1] and not (set(new) & rest): y = frozenset(rest | set(new))
                P[ix[x], ix[y] if y in ix else ix[x]] += 0.5 / len(pairs)
    return P


def components(P):
    n = len(P); lab = -np.ones(n, int); c = 0
    for i in range(n):
        if lab[i] < 0:
            st = [i]; lab[i] = c
            while st:
                for j in np.where((P[st.pop()] > 0) & (lab < 0))[0]: lab[j] = c; st.append(j)
            c += 1
    return c


def test_kernel_and_exact_pvalue_levels():
    """Symmetry, and P(p <= t) <= t computed exactly for eta <= 0, including reducible chains and short walks."""
    reducible = nontrivial = 0
    cases = [(s, 2, 2) for s in range(30)] + [(s, 6, 3) for s in range(100, 200)]    # second family: more constraints
    for seed, nb_, K in cases:
        N, B, C, S = instance(seed, nb=nb_, K=K); F = fiber(N, B, C, S, range(1, K))
        if len(F) < 3: continue
        P = kernel(F); assert np.allclose(P, P.T) and np.allclose(P.sum(1), 1)
        T = np.array([sum(S[a, 0] and S[b, 0] for a, b in x) for x in F]); nontrivial += T.std() > 0
        reducible += components(P) > 1 and T.std() > 0
        for L in (1, 3, 20):
            PL = np.linalg.matrix_power(P, L)
            for eta in (0., -.5, -2.):
                mu = np.exp(eta * T); mu /= mu.sum()
                for R in (4, 19):
                    ge = np.stack([PL[:, T >= t].sum(1) for t in T])          # ge[x0, h]
                    for m in range(1, R + 2):                                # p <= m/(R+1)
                        lvl = (mu[:, None] * PL * binom.cdf(m - 1, R, np.clip(ge, 0, 1))).sum()
                        assert lvl <= m / (R + 1) + 1e-9, (seed, L, eta, R, m, lvl)
    print("reducible fibers:", reducible, "non-constant statistic:", nontrivial); assert reducible >= 3 and nontrivial >= 20


def test_conditional_law_from_first_principles():
    """Statements 1 and 2: law of C given B computed from P(A) and the split, then compared on each fiber."""
    r = np.random.default_rng(5); N, eps = 5, .3; P = list(itertools.combinations(range(N), 2)); S = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 0]], bool).T
    for eta0 in (0., -.8):
        a = r.normal(size=N); pr = {(u, v): 1 / (1 + np.exp(-(a[u] + a[v] + eta0 * (S[u, 0] & S[v, 0]) + .9 * (S[u, 1] & S[v, 1])))) for u, v in P}
        B = {P[2]}; av = [e for e in P if e not in B]; law = {}
        for n in range(len(av) + 1):
            for G in itertools.combinations(av, n):
                A = B | set(G); pa = np.prod([pr[e] if e in A else 1 - pr[e] for e in P]); w = pa * eps ** n * (1 - eps) ** len(B); t = [sum(S[u, k] and S[v, k] for u, v in G) for k in (0, 1)]
                key = (tuple(np.bincount(np.array(G, int).ravel(), minlength=N)), t[1]); law.setdefault(key, []).append(w / np.exp(eta0 * t[0]))
        assert sum(len(x) > 1 for x in law.values()) > 20
        for x in law.values(): assert np.allclose(x, x[0], rtol=1e-9)


def test_implementation_matches_enumerated_kernel():
    for seed in (1, 4, 9):
        N, B, C, S = instance(seed); F = fiber(N, B, C, S, [1]); P = np.linalg.matrix_power(kernel(F), 3); ix = {x: i for i, x in enumerate(F)}
        E0 = np.array(C, np.int64); ptr, nbr = neighbour_lists(E0, N); bp, bn = neighbour_lists(np.array(B, np.int64), N)
        keep = np.array([2], np.uint64); cnt = np.zeros(len(F)); n = 20000
        for _ in range(n):
            E, q = E0.copy(), nbr.copy(); _walk(E, ptr, q, bp, bn, pack_masks(S), keep, 3)
            cnt[ix[frozenset(tuple(sorted(map(int, e))) for e in E)]] += 1
        assert np.abs(cnt / n - P[ix[frozenset(C)]]).max() < .015


def test_invariants_many_communities():
    """Degrees, disjointness from B and all conditioned counts are preserved with K > 64 (several mask words)."""
    r = np.random.default_rng(0); N, K = 200, 130; iu = np.array(list(itertools.combinations(range(N), 2)))
    E = iu[r.random(len(iu)) < .08]; h = r.random(len(E)) < .3; B, C = E[~h].astype(np.int64), E[h].astype(np.int64)
    S = r.random((N, K)) < .1; cnt = lambda X: (S[X[:, 0]] & S[X[:, 1]]).sum(0); ptr, nbr = neighbour_lists(C, N)
    keep = np.full(3, ~np.uint64(0)); keep[70 // 64] &= ~(np.uint64(1) << np.uint64(70 % 64)); X, q = C.copy(), nbr.copy()
    acc = _walk(X, ptr, q, *neighbour_lists(B, N), pack_masks(S), keep, 200000); o = np.arange(K) != 70
    assert acc > 0 and (np.bincount(X.ravel(), minlength=N) == np.bincount(C.ravel(), minlength=N)).all() and (cnt(X)[o] == cnt(C)[o]).all()
    k = lambda Y: {tuple(sorted(e)) for e in Y.tolist()}; assert len(k(X)) == len(C) and not k(X) & k(B)


def test_step_up():
    p = np.array([.001, .2, .013, .9]); assert step_up(p, .05).tolist() == [True, False, False, False]
    assert step_up(p, .05, "prds").tolist() == [True, False, True, False]
    K = 50; R = chains_needed(K, .05); q = np.ones(K); q[0] = 1 / (R + 1); assert step_up(q, .05)[0]
