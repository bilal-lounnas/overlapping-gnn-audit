"""Stage 4 rivals that score one given community with one detector run (docs/19_stage4_protocol.md).
focs         Palowitch 2019 (own implementation from the paper's text; its Algorithm 1 is published as a picture).
config_tail  exact P(internal edges >= observed) in the configuration model with self-loops and multi-edges allowed,
             the quantity for which He et al. (TKDE 2022) give an upper bound. No allowance for the search.
"""
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import hypergeom


def config_tail(E, s):
    d = np.bincount(E.ravel(), minlength=len(s)); D = int(d.sum()); a = int(d[s].sum()); b = D - a; k = int((s[E[:, 0]] & s[E[:, 1]]).sum()); lg = gammaln
    x = np.arange(max(0, (a - b + 1) // 2), a // 2 + 1); o = a - 2 * x; y = (b - o) // 2
    lp = lg(a + 1) - lg(x + 1) - x * np.log(2) + lg(b + 1) - lg(y + 1) - y * np.log(2) - lg(o + 1) - (lg(D + 1) - lg(D // 2 + 1) - D // 2 * np.log(2))
    return float(min(1., np.exp(logsumexp(lp[x >= k]))))


def focs(A, s, rng, rho=.25, outside=True):
    """A: sparse symmetric adjacency. outside=True scores a member as if it had been moved out of the community first."""
    s = s.copy(); N = len(s); d = np.asarray(A.sum(1)).ravel().astype(np.int64); D = int(d.sum()); dc = np.asarray(A @ s.astype(float)).ravel().astype(np.int64); best = 1.
    for _ in range(max(1, int(np.ceil(rho * s.sum())))):
        n = int(s.sum())
        if n < 3: break
        u = np.where(s)[0]; vol = int(d[s].sum()); cut = vol - int(dc[s].sum()); k, m = dc[u], d[u]
        if outside: hit = cut + 2 * k - m; tot = D - vol + m             # stubs leaving C\u, and all stubs outside C\u
        else: hit = np.full(len(u), cut); tot = np.full(len(u), D - vol)
        lo, hi = hypergeom.sf(k, tot, hit, m), hypergeom.sf(k - 1, tot, hit, m); p = np.where(np.isfinite(hi), rng.uniform(np.nan_to_num(lo), np.maximum(np.nan_to_num(hi, nan=1.), np.nan_to_num(lo))), 0.)
        q = np.argsort(-p); p1, p2 = p[q[0]], p[q[1]]; best = min(best, -np.expm1((N - n + 1) * (np.log1p(-min(p1, 1 - 1e-15)) - np.log1p(-min(p2, 1 - 1e-15)))))
        w = u[q[0]]; s[w] = False; dc -= np.asarray(A[[w]].todense()).ravel().astype(np.int64)
    return float(best)


def poisson_tail(S, C, N):
    """R3. Hidden internal edges against a Poisson law whose mean comes from the hidden degrees."""
    from scipy.stats import poisson
    d = np.bincount(C.ravel(), minlength=N).astype(float); s = np.asarray(S, float); k = (s[C[:, 0]] * s[C[:, 1]]).sum(0); m = ((d @ s) ** 2 - (d * d) @ s) / (2 * max(d.sum(), 1)); return poisson.sf(k - 1, np.maximum(m, 1e-12))


def leave_one_out_gain(S, B, C, N, eps, ridge=1., tol=1e-10):
    """R4. Hidden-edge log-likelihood lost, per hidden edge, when one community is removed and the model refitted on B.
    Same model and likelihood as evaluation/signals.py; each refit starts from the full solution."""
    from scipy.optimize import minimize; from scipy.special import expit
    Y = np.zeros((N, N)); Y[B[:, 0], B[:, 1]] = Y[B[:, 1], B[:, 0]] = 1; free = np.triu(Y == 0, 1); H = np.zeros((N, N), bool); H[C.min(1), C.max(1)] = True; free &= ~H; d = Y.sum(1); m = Y.sum() / 2; S = np.asarray(S, float); t = np.einsum("ik,ik->k", S, Y @ S) / 2; di = np.arange(N)
    def solve(J, x0):
        s, u = S[:, J], t[J]
        def f(x):
            a, e = x[1:N + 1], x[N + 1:]; M = x[0] + a[:, None] + a[None] + (s * e) @ s.T; L = np.logaddexp(0, M); L[di, di] = 0; P = expit(M); P[di, di] = 0
            return L.sum() / 2 - (x[0] * m + a @ d + e @ u) + ridge / 2 * (a @ a + e @ e), np.r_[P.sum() / 2 - m, P.sum(1) - d + ridge * a, np.einsum("ik,ik->k", s, P @ s) / 2 - u + ridge * e]
        x = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=300, ftol=tol, gtol=1e-3)).x; a = x[1:N + 1]; P = np.minimum(expit(x[0] + a[:, None] + a[None] + (s * x[N + 1:]) @ s.T), (1 - eps) * (1 - 1e-9)); q = eps / (1 - eps) * P / (1 - P); return x, np.log(q[H]).sum() + np.log1p(-q[free]).sum()
    K = S.shape[1]; q = Y.sum() / (N * (N - 1)); x, full = solve(list(range(K)), np.r_[np.log(q / (1 - q)), np.zeros(N + K)]); out = []
    for k in range(K): J = [j for j in range(K) if j != k]; out.append((full - solve(J, np.r_[x[:N + 1], x[N + 1:][J]])[1]) / len(C))
    return np.array(out)


def quality_size(S, E, N):
    """Modularity share and volume of each community, for the Kojaku-Masuda test."""
    s = np.asarray(S, float); d = np.bincount(E.ravel(), minlength=N); v = d @ s; return (s[E[:, 0]] * s[E[:, 1]]).sum(0) / len(E) - (v / (2 * len(E))) ** 2, v


def qs_p(q, v, q0, v0):
    """R6. P(quality >= q | size = v) under a Gaussian kernel density of the communities found on random copies (Scott's rule)."""
    from scipy.stats import norm
    n = len(q0); h = n ** (-1 / 6); sq, sv = q0.std(ddof=1), v0.std(ddof=1); g = np.corrcoef(q0, v0)[0, 1]; z = (v[:, None] - v0) / (sv * h); w = -z * z / 2; w = np.exp(w - w.max(1, keepdims=True))
    return (w * norm.sf(((q[:, None] - q0) / (sq * h) - g * z) / np.sqrt(1 - g * g))).sum(1) / w.sum(1)


def f1(S, T): S, T = np.asarray(S, float), np.asarray(T, float); return 2 * (S.T @ T) / np.maximum(S.sum(0)[:, None] + T.sum(0), 1)
