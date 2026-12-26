"""Same test as swap_test, parallel over communities and truncated without changing any decision.

Once 1 + #{T_r >= T_0} exceeds (R + 1) * p_stop, the final p-value is certain to exceed p_stop. With
p_stop = alpha / H_K, the largest Benjamini-Yekutieli threshold, such a community can never be certified and its
exact p-value does not affect the others. Its reported p is then a lower bound, flagged 'truncated'.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np, numba as nb
from .swap_test import neighbour_lists, pack_masks, _walk, _count


@nb.njit(cache=True, nogil=True)
def _run(E0, ptr, nbr0, bptr, bnbr, mask, keep, s, R, L, seed, limit):
    np.random.seed(seed); H, hn = E0.copy(), nbr0.copy(); t0 = _count(E0, s); acc = _walk(H, ptr, hn, bptr, bnbr, mask, keep, L); ge = 1; r = 0
    while r < R and ge <= limit:
        E, n = H.copy(), hn.copy(); acc += _walk(E, ptr, n, bptr, bnbr, mask, keep, L); ge += _count(E, s) >= t0; r += 1
    return t0, ge, r, acc


def swap_test_fast(C, B, S, R, seed, p_stop=1., L_mult=4, threads=1):
    S = np.asarray(S, bool); N, K = S.shape; C, B = np.asarray(C, np.int64).reshape(-1, 2), np.asarray(B, np.int64).reshape(-1, 2)
    ptr, nbr = neighbour_lists(C, N); bptr, bnbr = neighbour_lists(B, N); mask = pack_masks(S); L = int(L_mult * len(C)); limit = (R + 1) * p_stop * (1 + 1e-9)
    def one(k):
        keep = np.full(mask.shape[1], ~np.uint64(0)); keep[k // 64] &= ~(np.uint64(1) << np.uint64(k % 64))
        return _run(C, ptr, nbr, bptr, bnbr, mask, keep, S[:, k], R, L, int(np.random.SeedSequence([seed, k]).generate_state(1)[0]), limit)
    with ThreadPoolExecutor(threads) as ex: q = list(ex.map(one, range(K)))
    return dict(p=np.array([x[1] / (R + 1) for x in q]), T=np.array([x[0] for x in q]), truncated=np.array([x[2] < R for x in q], bool), runs=np.array([x[2] for x in q]), acceptance=np.array([x[3] / max(1, (x[2] + 1) * L) for x in q]), R=R, L=L)
