"""Compiled Besag-Clifford edge-swap test. Memberships are 64-bit masks (K<=64), so checking that
every conditioned community count is preserved costs O(1) per proposal."""
import numpy as np, numba as nb
@nb.njit(cache=True)
def walk(C, A, mask, keep, steps, seed):
    np.random.seed(seed); C = C.copy(); A = A.copy(); m = len(C)      # A: 1 = fitting edge or current test edge
    for _ in range(steps):
        i, j = np.random.randint(m), np.random.randint(m)
        if i == j: continue
        a, b, c, d = C[i, 0], C[i, 1], C[j, 0], C[j, 1]
        if np.random.random() < .5: c, d = d, c
        if a == d or c == b or A[a, d] or A[c, b] or (a == c and b == d) or (a == b): continue
        x, y = mask[a] & mask[b] & keep, mask[c] & mask[d] & keep
        z, w = mask[a] & mask[d] & keep, mask[c] & mask[b] & keep
        if (x ^ y) != (z ^ w) or (x & y) != (z & w): continue
        if (a == c) or (b == d): continue                               # swap would change nothing
        A[a, b] = A[b, a] = A[c, d] = A[d, c] = 0
        A[a, d] = A[d, a] = A[c, b] = A[b, c] = 1
        C[i, 0], C[i, 1], C[j, 0], C[j, 1] = a, d, c, b
    return C, A
@nb.njit(cache=True)
def counts(C, S):
    t = np.zeros(S.shape[1], np.int64)
    for i in range(len(C)):
        for k in range(S.shape[1]): t[k] += S[C[i, 0], k] & S[C[i, 1], k]
    return t
def pvals(test, fit, S, keep, R, seed, mult=4):
    """keep: list of community indices whose hidden-edge counts are held fixed."""
    N = len(S); A = np.zeros((N, N), np.uint8); A[fit[0], fit[1]] = A[fit[1], fit[0]] = 1
    A[test[0], test[1]] = A[test[1], test[0]] = 1
    mask = (S.astype(np.uint64) << np.arange(S.shape[1], dtype=np.uint64)).sum(1).astype(np.uint64)
    kp = np.uint64(sum(1 << int(k) for k in keep)); C = test.T.astype(np.int64).copy(); L = mult*len(C)
    t = counts(C, S); hub, HA = walk(C, A, mask, kp, L, seed); ge = np.zeros(len(t), int)
    for r in range(R): ge += counts(walk(hub, HA, mask, kp, L, seed+r+1)[0], S) >= t
    return (1+ge)/(R+1)
def by(p, alpha):
    m = len(p); o = np.sort(p); ok = np.where(o <= alpha*np.arange(1, m+1)/m/(1/np.arange(1, m+1)).sum())[0]
    return p <= (o[ok[-1]] if len(ok) else -1)
