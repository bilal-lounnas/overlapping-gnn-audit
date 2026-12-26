"""Cover-comparison metrics. P, T: boolean (N, K) predicted and true covers. Empty columns are ignored."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _h(w, n): w = np.asarray(w, float); return np.where(w > 0, -w * np.log2(np.maximum(w, 1e-300) / n), 0.)


def onmi(P, T):
    """McDaid et al., normalised by the larger entropy (same definition as the authors' overlapping_nmi)."""
    P, T = P[:, P.any(0)].astype(float), T[:, T.any(0)].astype(float); n = len(P)
    if P.shape[1] == 0 or T.shape[1] == 0: return 0.
    d = P.T @ T; sp_, st = P.sum(0)[:, None], T.sum(0)[None]; c, b = sp_ - d, st - d; a = n - b - c - d
    ent = lambda s: _h(s, n) + _h(n - s, n); ok = _h(a, n) + _h(d, n) >= _h(b, n) + _h(c, n); joint = _h(a, n) + _h(b, n) + _h(c, n) + _h(d, n)
    HP, HT = ent(P.sum(0)).sum(), ent(T.sum(0)).sum(); m = max(HP, HT)
    if m == 0: return 0.
    cp = np.where(ok, joint - ent(st), ent(sp_)).min(1).sum(); ct = np.where(ok, joint - ent(sp_), ent(st)).min(0).sum()
    return float(.5 * (HP + HT - cp - ct) / m)


def omega(P, T, block=2000):
    """Chance-corrected agreement on the number of shared communities, over all node pairs."""
    n = len(P); P, T = P.astype(np.float32), T.astype(np.float32); k = max(P.shape[1], T.shape[1]) + 1; J = np.zeros(k * k)
    for i in range(0, n, block):
        x, y = np.rint(P[i:i + block] @ P.T).astype(np.int32), np.rint(T[i:i + block] @ T.T).astype(np.int32); r = np.arange(len(x)); J += np.bincount((x * k + y).ravel(), minlength=k * k); np.subtract.at(J, x[r, i + r] * k + y[r, i + r], 1)
    J = J.reshape(k, k) / (n * (n - 1)); e = float(J.sum(1) @ J.sum(0)); return float((np.trace(J) - e) / (1 - e)) if e < 1 else 0.


def scores(P, T):
    P, T = P[:, P.any(0)], T[:, T.any(0)]; out = dict(onmi=onmi(P, T), omega=omega(P, T), coverage=float(P.any(1).mean()), K_hat=P.shape[1], mean_memberships=float(P.sum(1).mean()))
    if P.shape[1] == 0: return out | dict(f1=0., precision=0., recall=0., jaccard=0., best_f1=0.)
    d = P.astype(float).T @ T.astype(float); a, b = P.sum(0)[:, None], T.sum(0)[None]; F = 2 * d / (a + b); J = d / (a + b - d); i, j = linear_sum_assignment(-F); tp = d[i, j].sum(); pr, rc = tp / P.sum(), tp / T.sum()
    return out | dict(f1=float(2 * pr * rc / max(pr + rc, 1e-12)), precision=float(pr), recall=float(rc), jaccard=float((J.max(0).mean() + J.max(1).mean()) / 2), best_f1=float((F.max(0).mean() + F.max(1).mean()) / 2))
