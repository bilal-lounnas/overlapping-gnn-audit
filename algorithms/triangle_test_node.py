"""Swap test with the triangle count of EVERY NODE of B u C held fixed (docs/10_node_triangle_protocol.md).

Like triangle_test.py, but the distance to the fiber is D = sum_v |t_v - t0_v| and excursions are bounded: one that has
not returned within `excursion` steps is undone and counts as a visit. Reversing a returning path keeps its length and
its probability (both ends have weight 1), so the watched chain is symmetric for any constant lam and excursion. No walk fails.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np, numba as nb
from .swap_test import pack_masks, _count
from .triangle_test import bit_adjacency, _pop, _has, _flip


@nb.njit(cache=True, nogil=True)
def node_triangles(A, E):
    t = np.zeros(len(A), np.int64)
    for i in range(len(E)):
        c = 0
        for w in range(A.shape[1]): c += _pop(A[E[i, 0], w] & A[E[i, 1], w])
        t[E[i, 0]] += c; t[E[i, 1]] += c
    return t // 2


@nb.njit(cache=True, nogil=True, inline="always")
def _shift(D, v, g):
    o = D[v]; D[v] = o + g; return abs(o + g) - abs(o)


@nb.njit(cache=True, nogil=True)
def _edge(A, D, u, v, sign):
    """Add (sign 1) or remove (-1) edge uv; updates A and the deviations D; returns the change of sum |D|."""
    c, g = 0, 0
    for w in range(A.shape[1]):
        x = A[u, w] & A[v, w]
        while x:
            low = x & (~x + np.uint64(1)); g += _shift(D, 64 * w + _pop(low - np.uint64(1)), sign); c += 1; x ^= low
    _flip(A, u, v); return g + _shift(D, u, sign * c) + _shift(D, v, sign * c)


@nb.njit(cache=True, nogil=True)
def _walk_node(E, A, mask, keep, visits, lam, excursion):
    """In place. Returns accepted moves, steps, completed excursions that left and returned, and undone excursions."""
    m, W = len(E), mask.shape[1]; D = np.zeros(len(A), np.int64); log = np.zeros((excursion + 1, 6), np.int64)
    acc = steps = back = undone = seen = dist = n = out = 0
    if m < 2: return 0, 0, 0, 0
    while seen < visits:
        steps += 1; i = np.random.randint(m); j = np.random.randint(m - 1); j += j >= i
        a, b = E[i, 0], E[i, 1]
        if np.random.random() < 0.5: c, d = E[j, 0], E[j, 1]
        else: c, d = E[j, 1], E[j, 0]
        ok = not (a == d or c == b or a == c or b == d)
        if ok:
            for w in range(W):
                x, y = mask[a, w] & mask[b, w] & keep[w], mask[c, w] & mask[d, w] & keep[w]
                z, q = mask[a, w] & mask[d, w] & keep[w], mask[c, w] & mask[b, w] & keep[w]
                if (x ^ y) != (z ^ q) or (x & y) != (z & q): ok = False; break
        if ok and not _has(A, a, d) and not _has(A, c, b):
            g = _edge(A, D, a, b, -1); g += _edge(A, D, c, d, -1); g += _edge(A, D, a, d, 1); g += _edge(A, D, c, b, 1)
            if g <= 0 or (lam < np.inf and np.random.random() < np.exp(-lam * g)):
                log[n, 0], log[n, 1], log[n, 2], log[n, 3], log[n, 4], log[n, 5] = i, j, a, b, c, d; n += 1
                dist += g; E[i, 1] = d; E[j, 0], E[j, 1] = c, b; acc += 1
            else: _edge(A, D, c, b, -1); _edge(A, D, a, d, -1); _edge(A, D, c, d, 1); _edge(A, D, a, b, 1)
        if dist == 0: back += out > 0; seen += 1; n = out = 0
        else:
            out += 1
            if out >= excursion:
                while n:
                    n -= 1; i, j, a, b, c, d = log[n]; _edge(A, D, c, b, -1); _edge(A, D, a, d, -1); _edge(A, D, c, d, 1); _edge(A, D, a, b, 1)
                    E[i, 0], E[i, 1] = a, b; E[j, 0], E[j, 1] = c, d; acc -= 1
                dist = out = 0; undone += 1; seen += 1
    return acc, steps, back, undone


@nb.njit(cache=True, nogil=True)
def _run(E0, A0, mask, keep, s, R, L, seed, limit, lam, excursion):
    np.random.seed(seed); H, AH = E0.copy(), A0.copy(); t0 = _count(E0, s); acc, st, _, _ = _walk_node(H, AH, mask, keep, L, lam, excursion); ge = 1; r = 0; s1 = 0.; s2 = 0.; new = 0
    for i in range(len(H)): new += not _in(E0, H[i, 0], H[i, 1])
    while r < R and ge <= limit:
        E, A = H.copy(), AH.copy(); x, y, _, _ = _walk_node(E, A, mask, keep, L, lam, excursion); acc += x; st += y; T = _count(E, s); ge += T >= t0; s1 += T; s2 += T * T; r += 1
    m = s1 / max(r, 1); return t0, ge, r, acc, st, m, np.sqrt(max(s2 / max(r, 1) - m * m, 0.)), new / max(len(H), 1)


@nb.njit(cache=True, nogil=True)
def _in(E, u, v):
    for i in range(len(E)):
        if (E[i, 0] == u and E[i, 1] == v) or (E[i, 0] == v and E[i, 1] == u): return True
    return False


def node_triangle_test(C, B, S, R, seed, p_stop=1., L_mult=64, lam=.5, excursion=100, threads=1):
    """Same meaning as triangle_test. 'moved' is the share of hidden edges replaced after one walk of length L."""
    S = np.asarray(S, bool); N, K = S.shape; C, B = np.asarray(C, np.int64).reshape(-1, 2), np.asarray(B, np.int64).reshape(-1, 2)
    A = bit_adjacency(np.concatenate([B, C]), N); mask = pack_masks(S); L = int(L_mult * len(C)); limit = (R + 1) * p_stop * (1 + 1e-9)
    def one(k):
        keep = np.full(mask.shape[1], ~np.uint64(0)); keep[k // 64] &= ~(np.uint64(1) << np.uint64(k % 64))
        return _run(C, A, mask, keep, S[:, k], R, L, int(np.random.SeedSequence([seed, k]).generate_state(1)[0]), limit, float(lam), excursion)
    with ThreadPoolExecutor(threads) as ex: q = list(ex.map(one, range(K)))
    st = np.array([max(x[4], 1) for x in q]); n = np.array([x[2] for x in q])
    return dict(p=np.array([x[1] / (R + 1) for x in q]), T=np.array([x[0] for x in q]), truncated=n < R, acceptance=np.array([x[3] for x in q]) / st, return_rate=(n + 1) * L / st, null_mean=np.array([x[5] for x in q]), null_sd=np.array([x[6] for x in q]), moved=np.array([x[7] for x in q]), R=R, L=L)
