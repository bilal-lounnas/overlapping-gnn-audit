"""Which community effects can be separated from degree effects and from each other?  Uses B only.

On the pairs available given B, regress the indicator 1{u,v in S_k} on the N degree effects and the
other indicators. frac_k = residual sum of squares / total. frac_k = 0 means exact non-identifiability.
"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg, LinearOperator


def residual_gram(S, B, N):
    S = np.asarray(S, float); K = S.shape[1]
    A = sp.coo_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), (N, N)).tocsr(); A = A + A.T
    b = np.asarray(A.sum(1)).ravel(); Q = S[B[:, 0]] * S[B[:, 1]]; n = S.T @ S
    G = n * (n - 1) / 2 - Q.T @ Q
    X = S * (S.sum(0)[None] - 1 - A @ S)
    P = LinearOperator((N, N), matvec=lambda x: (N - 2 - b) * x.ravel() + x.sum() - A @ x.ravel(), dtype=float)
    M = LinearOperator((N, N), matvec=lambda x: x.ravel() / np.maximum(N - 1 - b, 1), dtype=float)
    Y = np.zeros_like(X)
    for k in range(K):
        Y[:, k], info = cg(P, X[:, k], rtol=1e-11, maxiter=2000, M=M)
    Gr = G - X.T @ Y
    return (Gr + Gr.T) / 2, np.maximum(np.diag(G), 1e-12)


def fractions(Gr, g, J):
    """Residual fraction of every accepted community given degrees and the other accepted ones."""
    J = list(J); D = np.sqrt(g[J]); Z = Gr[np.ix_(J, J)] / D[:, None] / D[None]
    w, V = np.linalg.eigh(Z); inv = (V ** 2 / np.maximum(w, 1e-12)[None]).sum(1)
    return 1 / inv


def lift(S, B, N):
    d = np.bincount(B.ravel(), minlength=N).astype(float); s = np.asarray(S, float)
    inside = (s[B[:, 0]] * s[B[:, 1]]).sum(0); exp = ((d @ s) ** 2 - (d * d) @ s) / (2 * max(d.sum(), 1))
    return inside / np.maximum(exp, 1e-12)


def select_identifiable(S, B, tau=0.10):
    """Keep communities greedily by fitting-graph lift. Returns kept indices and {dropped: closest kept}."""
    N, K = S.shape; Gr, g = residual_gram(S, B, N); lf = lift(S, B, N); kept, alias = [], {}
    for k in np.argsort(-lf, kind="stable"):
        if Gr[k, k] / g[k] < tau or (kept and fractions(Gr, g, kept + [k]).min() < tau):
            if kept:
                c = np.abs(Gr[k, kept]) / np.sqrt(np.maximum(np.diag(Gr)[kept], 1e-12)); alias[int(k)] = int(kept[int(np.argmax(c))])
            else: alias[int(k)] = -1
        else: kept.append(int(k))
    return sorted(kept), alias, (dict(zip(kept, fractions(Gr, g, kept))) if kept else {})
