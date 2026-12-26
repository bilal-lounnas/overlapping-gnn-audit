"""Graph-level signals that reported communities are real (docs/15_stage3_protocol.md, section 3). Higher = more real."""
import numpy as np, scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit


def _fit(Y, S, ridge=1.):
    """Logistic edge model, logit = c + a_u + a_v + sum_k eta_k S_uk S_vk over all pairs; ridge/2 * (|a|^2 + |eta|^2)."""
    N, K = S.shape; S = S.astype(float); off = ~np.eye(N, dtype=bool); d = Y.sum(1); dens = Y.sum() / (N * (N - 1)); t = np.einsum("ik,ik->k", S, Y @ S) / 2; m = Y.sum() / 2
    def logits(x): a = x[1:N + 1]; return x[0] + a[:, None] + a[None] + (S * x[N + 1:]) @ S.T
    def f(x):
        M = logits(x); P = expit(M); a, e = x[1:N + 1], x[N + 1:]; L = np.logaddexp(0, M); P[~off] = 0
        val = L[off].sum() / 2 - (x[0] * m + a @ d + e @ t) + ridge / 2 * (a @ a + e @ e)
        return val, np.r_[P.sum() / 2 - m, P.sum(1) - d + ridge * a, np.einsum("ik,ik->k", S, P @ S) / 2 - t + ridge * e]
    x0 = np.r_[np.log(dens / (1 - dens)), np.zeros(N + K)]; o = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=300, ftol=1e-10, gtol=1e-3)); return expit(logits(o.x))


def heldout_gain(S, B, C, N, eps):
    """Log-likelihood of the hidden edges over all pairs outside B, communities minus degrees only, per hidden edge.
    P(pair in B) = (1 - eps) p, so P(hidden | not in B) = eps p / (1 - (1 - eps) p)."""
    Y = np.zeros((N, N)); Y[B[:, 0], B[:, 1]] = Y[B[:, 1], B[:, 0]] = 1; free = np.triu(Y == 0, 1); H = np.zeros((N, N), bool); H[C.min(1), C.max(1)] = True
    def ll(P):
        P = np.minimum(P, (1 - eps) * (1 - 1e-9)); q = eps / (1 - eps) * P / (1 - P); return np.log(q[H]).sum() + np.log1p(-q[free & ~H]).sum()
    return float((ll(_fit(Y, S)) - ll(_fit(Y, S[:, :0]))) / len(C))


def modularity(S, E, N):
    """Overlapping modularity; each node's weight is split equally over its communities. Nodes in none are left out."""
    W = S / np.maximum(S.sum(1, keepdims=True), 1); d = np.bincount(E.ravel(), minlength=N); m = len(E)
    return float(((W[E[:, 0]] * W[E[:, 1]]).sum(0) / m - ((d @ W) / (2 * m)) ** 2).sum())


def min_adjusted_by(p):
    """Smallest Benjamini-Yekutieli-adjusted p-value, not cut at 1 (keeps the ranking, same decisions)."""
    p = np.sort(np.asarray(p, float)); K = len(p); i = np.arange(1, K + 1); return float((p * K * (1 / i).sum() / i).min())


def auc_matrix(pos, neg):
    """1, 1/2 or 0 for every (with, without) pair; its mean is the AUC."""
    a, b = np.asarray(pos)[:, None], np.asarray(neg)[None]; return (a > b) + .5 * (a == b)
