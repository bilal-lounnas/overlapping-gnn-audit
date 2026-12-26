"""Triangle-aware conditional swap test (docs/08_triangle_test_protocol.md, statement 9).

Held fixed: hidden-edge degrees, hidden counts of the other communities, and the number of triangles t(B u C) of the
whole graph. The walk is a Metropolis chain on the larger space where t may vary, with weight exp(-lam |t - t0|), and
time is counted only at visits to t = t0. Watched at those visits, the chain is symmetric on the fiber, for any lam.
lam = inf gives the plain chain that rejects every change of t.

Adjacency is a bit matrix (N^2 / 8 bytes), meant for graphs up to a few thousand nodes.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np, numba as nb
from .swap_test import pack_masks, _count


def bit_adjacency(E, N):
    M = np.zeros((N, (N + 63) // 64 * 64), np.uint8); M[E[:, 0], E[:, 1]] = 1; M[E[:, 1], E[:, 0]] = 1
    return np.packbits(M, axis=1, bitorder="little").view(np.uint64).copy()


@nb.njit(cache=True, nogil=True, inline="always")
def _pop(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555)); x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    return np.int64((((x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)) * np.uint64(0x0101010101010101)) >> np.uint64(56))


@nb.njit(cache=True, nogil=True, inline="always")
def _common(A, u, v):
    c = 0
    for w in range(A.shape[1]): c += _pop(A[u, w] & A[v, w])
    return c


@nb.njit(cache=True, nogil=True, inline="always")
def _has(A, u, v): return (A[u, v >> 6] >> np.uint64(v & 63)) & np.uint64(1) != 0


@nb.njit(cache=True, nogil=True, inline="always")
def _flip(A, u, v):
    A[u, v >> 6] ^= np.uint64(1) << np.uint64(v & 63); A[v, u >> 6] ^= np.uint64(1) << np.uint64(u & 63)


@nb.njit(cache=True, nogil=True)
def triangles(A, E):
    t = 0
    for i in range(len(E)): t += _common(A, E[i, 0], E[i, 1])
    return t // 3


@nb.njit(cache=True, nogil=True)
def _walk_tri(E, A, mask, keep, visits, lam, max_steps):
    """In place. A is the adjacency of B u C, E the hidden edges. Ends at the given number of visits to t = t0.
    Returns accepted moves and steps; steps = -1 if max_steps was reached (the caller must raise, never ignore)."""
    m, W, acc, dt, seen, steps = len(E), mask.shape[1], 0, 0, 0, 0
    if m < 2: return 0, 0
    while seen < visits:
        steps += 1
        if steps > max_steps: return acc, -1
        i = np.random.randint(m); j = np.random.randint(m - 1); j += j >= i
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
            g = -_common(A, a, b); _flip(A, a, b); g -= _common(A, c, d); _flip(A, c, d)
            g += _common(A, a, d); _flip(A, a, d); g += _common(A, c, b); _flip(A, c, b)
            up = abs(dt + g) - abs(dt)
            if up <= 0 or (lam < np.inf and np.random.random() < np.exp(-lam * up)):
                dt += g; E[i, 1] = d; E[j, 0], E[j, 1] = c, b; acc += 1
            else: _flip(A, a, d); _flip(A, c, b); _flip(A, a, b); _flip(A, c, d)
        seen += dt == 0
    return acc, steps


@nb.njit(cache=True, nogil=True)
def _run(E0, A0, mask, keep, s, R, L, seed, limit, lam, max_steps):
    np.random.seed(seed); H, AH = E0.copy(), A0.copy(); t0 = _count(E0, s); acc, st = _walk_tri(H, AH, mask, keep, L, lam, max_steps); tot = st; ge = 1; r = 0; s1 = 0.; s2 = 0.
    if st < 0: return t0, ge, r, acc, -1, 0., 0.
    while r < R and ge <= limit:
        E, A = H.copy(), AH.copy(); x, st = _walk_tri(E, A, mask, keep, L, lam, max_steps)
        if st < 0: return t0, ge, r, acc, -1, 0., 0.
        acc += x; tot += st; T = _count(E, s); ge += T >= t0; s1 += T; s2 += T * T; r += 1
    m = s1 / max(r, 1); return t0, ge, r, acc, tot, m, np.sqrt(max(s2 / max(r, 1) - m * m, 0.))


def triangle_test(C, B, S, R, seed, p_stop=1., L_mult=4, lam=1., threads=1, step_cap=2000):
    """Same arguments and meaning as swap_test_fast. step_cap * L bounds one walk; reaching it raises an error."""
    S = np.asarray(S, bool); N, K = S.shape; C, B = np.asarray(C, np.int64).reshape(-1, 2), np.asarray(B, np.int64).reshape(-1, 2)
    A = bit_adjacency(np.concatenate([B, C]), N); mask = pack_masks(S); L = int(L_mult * len(C)); limit = (R + 1) * p_stop * (1 + 1e-9)
    def one(k):
        keep = np.full(mask.shape[1], ~np.uint64(0)); keep[k // 64] &= ~(np.uint64(1) << np.uint64(k % 64))
        return _run(C, A, mask, keep, S[:, k], R, L, int(np.random.SeedSequence([seed, k]).generate_state(1)[0]), limit, float(lam), step_cap * max(L, 1))
    with ThreadPoolExecutor(threads) as ex: q = list(ex.map(one, range(K)))
    if any(x[4] < 0 for x in q): raise RuntimeError("walk did not return to the fiber often enough; raise lam or step_cap")
    st = np.array([max(x[4], 1) for x in q]); n = np.array([x[2] for x in q])
    return dict(p=np.array([x[1] / (R + 1) for x in q]), T=np.array([x[0] for x in q]), truncated=n < R, acceptance=np.array([x[3] for x in q]) / st, return_rate=(n + 1) * L / st, null_mean=np.array([x[5] for x in q]), null_sd=np.array([x[6] for x in q]), R=R, L=L)


def randomise_keep_triangles(E, N, rng, mult=100, lam=1.):
    """Randomise a whole graph with degrees and triangle count fixed (approximately uniform: finite walk)."""
    X = E[rng.permutation(len(E))].astype(np.int64); A = bit_adjacency(X, N); _seed(int(rng.integers(2**31)))
    _, st = _walk_tri(X, A, np.zeros((N, 1), np.uint64), np.zeros(1, np.uint64), mult * len(X), lam, 2000 * mult * len(X))
    if st < 0: raise RuntimeError("no return")
    return np.sort(X, 1)


@nb.njit
def _seed(s): np.random.seed(s)
