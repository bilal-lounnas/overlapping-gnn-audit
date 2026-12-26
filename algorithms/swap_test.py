"""Conditional edge-swap test for candidate communities (docs/02_phase2_proposal_v3.md, section 3).

State space: simple graphs with the hidden graph's degrees, disjoint from the fitting graph B, with the
hidden-edge counts of all conditioning communities held fixed. Degrees never change, so neighbour lists
keep their size and no hash table is needed. Memberships are bit masks of ceil(K/64) words.
"""
import numpy as np
import numba as nb


def neighbour_lists(edges, N):
    """edges: (m, 2). Returns CSR (ptr, sorted neighbours)."""
    u = np.concatenate([edges[:, 0], edges[:, 1]]); v = np.concatenate([edges[:, 1], edges[:, 0]])
    o = np.lexsort((v, u))
    return np.concatenate([[0], np.cumsum(np.bincount(u, minlength=N))]).astype(np.int64), v[o].astype(np.int64)


def pack_masks(S):
    """Boolean (N, K) -> uint64 (N, ceil(K/64))."""
    N, K = S.shape; W = max(1, (K + 63) // 64); out = np.zeros((N, W), np.uint64)
    for k in range(K):
        out[S[:, k], k // 64] |= np.uint64(1) << np.uint64(k % 64)
    return out


@nb.njit(cache=True, nogil=True)
def _in(ptr, nbr, u, v):
    if ptr[u + 1] - ptr[u] > ptr[v + 1] - ptr[v]: u, v = v, u
    for t in range(ptr[u], ptr[u + 1]):
        if nbr[t] == v: return True
    return False


@nb.njit(cache=True, nogil=True)
def _replace(ptr, nbr, u, old, new):
    for t in range(ptr[u], ptr[u + 1]):
        if nbr[t] == old:
            nbr[t] = new; return


@nb.njit(cache=True, nogil=True)
def _walk(E, ptr, nbr, bptr, bnbr, mask, keep, steps):
    """In place. Symmetric kernel: two distinct edges, one of two re-pairings; invalid results stay put."""
    m, W, acc = len(E), mask.shape[1], 0
    if m < 2: return 0
    for _ in range(steps):
        i = np.random.randint(m); j = np.random.randint(m - 1); j += j >= i
        a, b = E[i, 0], E[i, 1]
        if np.random.random() < 0.5: c, d = E[j, 0], E[j, 1]
        else: c, d = E[j, 1], E[j, 0]
        if a == d or c == b or a == c or b == d: continue
        ok = True
        for w in range(W):
            x, y = mask[a, w] & mask[b, w] & keep[w], mask[c, w] & mask[d, w] & keep[w]
            z, q = mask[a, w] & mask[d, w] & keep[w], mask[c, w] & mask[b, w] & keep[w]
            if (x ^ y) != (z ^ q) or (x & y) != (z & q): ok = False; break
        if not ok or _in(ptr, nbr, a, d) or _in(ptr, nbr, c, b) or _in(bptr, bnbr, a, d) or _in(bptr, bnbr, c, b): continue
        _replace(ptr, nbr, a, b, d); _replace(ptr, nbr, b, a, c); _replace(ptr, nbr, c, d, b); _replace(ptr, nbr, d, c, a)
        E[i, 1] = d; E[j, 0], E[j, 1] = c, b; acc += 1
    return acc


@nb.njit(cache=True, nogil=True)
def _count(E, s):
    t = 0
    for i in range(len(E)): t += s[E[i, 0]] and s[E[i, 1]]
    return t


@nb.njit(cache=True, nogil=True)
def _besag_clifford(E0, ptr, nbr0, bptr, bnbr, mask, keep, s, R, L, seed):
    np.random.seed(seed)
    H, hn = E0.copy(), nbr0.copy(); T = np.zeros(R + 1, np.int64); T[0] = _count(E0, s)
    acc = _walk(H, ptr, hn, bptr, bnbr, mask, keep, L)
    for r in range(1, R + 1):
        E, n = H.copy(), hn.copy()
        acc += _walk(E, ptr, n, bptr, bnbr, mask, keep, L); T[r] = _count(E, s)
    return T, acc


def swap_test(C, B, S, R, seed, L_mult=4, condition=True):
    """C, B: (m, 2) hidden / fitting edges. S: boolean (N, K). Returns a dict of arrays over communities.

    condition=True holds every other community's hidden count fixed; False uses degrees only.
    L and R depend only on B and on fiber-constant quantities, as the validity proof requires.
    """
    S = np.asarray(S, bool); N, K = S.shape
    C, B = np.asarray(C, np.int64).reshape(-1, 2), np.asarray(B, np.int64).reshape(-1, 2)
    ptr, nbr = neighbour_lists(C, N); bptr, bnbr = neighbour_lists(B, N); mask = pack_masks(S)
    full = np.full(mask.shape[1], ~np.uint64(0)); L = int(L_mult * len(C))
    p, t0, sd, ac = np.ones(K), np.zeros(K, int), np.zeros(K), np.zeros(K)
    for k in range(K):
        keep = full.copy() if condition else np.zeros_like(full)
        if condition: keep[k // 64] &= ~(np.uint64(1) << np.uint64(k % 64))
        sk = int(np.random.SeedSequence([seed, k]).generate_state(1)[0])
        T, acc = _besag_clifford(C, ptr, nbr, bptr, bnbr, mask, keep, S[:, k], R, L, sk)
        p[k] = (T >= T[0]).sum() / (R + 1); t0[k] = T[0]; sd[k] = T[1:].std(); ac[k] = acc / max(1, (R + 1) * L)
    return dict(p=p, T=t0, null_sd=sd, acceptance=ac, testable=sd > 0, R=R, L=L)
