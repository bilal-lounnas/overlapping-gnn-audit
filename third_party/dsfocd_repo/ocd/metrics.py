"""Evaluation metrics. overlapping_nmi follows McDaid et al. (2011) as implemented in NOCD (Shchur & Guennemann, 2019);
vectorised here but numerically identical."""
import numpy as np
from sklearn import metrics as skm
from scipy.optimize import linear_sum_assignment


def _h(w, n):
    w = np.asarray(w, dtype=np.float64)
    out = np.zeros_like(w)
    m = w > 0
    out[m] = -w[m] * np.log2(w[m] / n)
    return out


def overlapping_nmi(X, Y):
    """X, Y: binary [N, m], [N, n]. Returns McDaid ONMI (max normalisation)."""
    import scipy.sparse as sp
    X = sp.csc_matrix(np.asarray(X) > 0, dtype=np.float64)
    Y = sp.csc_matrix(np.asarray(Y) > 0, dtype=np.float64)
    n = X.shape[0]

    def Huncond(M):
        s = np.asarray(M.sum(0)).ravel()
        return float((_h(s, n) + _h(n - s, n)).sum())

    def Hcond(P, Q):
        # conditional entropy H(P_i | Q_j) for all pairs, McDaid constraint, min over j, summed over i
        if P.shape[1] == 0:
            return 0.0
        if Q.shape[1] == 0:
            return Huncond(P)
        d = np.asarray((P.T @ Q).todense())  # x=1, y=1
        c = np.asarray(P.sum(0)).ravel()[:, None] - d            # x=1, y=0
        b = np.asarray(Q.sum(0)).ravel()[None, :] - d            # x=0, y=1
        a = n - b - c - d                    # x=0, y=0
        ha, hb, hc, hd = _h(a, n), _h(b, n), _h(c, n), _h(d, n)
        full = ha + hb + hc + hd - _h(b + d, n) - _h(a + c, n)
        alt = _h(c + d, n) + _h(a + b, n)
        H = np.where(ha + hd >= hb + hc, full, alt)
        return float(H.min(1).sum())

    HX, HY = Huncond(X), Huncond(Y)
    if max(HX, HY) == 0:
        return 0.0
    I = 0.5 * (HX + HY - Hcond(X, Y) - Hcond(Y, X))
    return I / max(HX, HY)


def symmetric_jaccard(F1, F2):
    import scipy.sparse as sp
    F1 = sp.csc_matrix(np.asarray(F1) > 0, dtype=np.float64)
    F2 = sp.csc_matrix(np.asarray(F2) > 0, dtype=np.float64)
    inter = np.asarray((F1.T @ F2).todense())
    union = np.asarray(F1.sum(0)).ravel()[:, None] + np.asarray(F2.sum(0)).ravel()[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return 0.5 * (jac.max(0).mean() + jac.max(1).mean())


def overlapping_f1(Zp, Zt):
    """Average best-match F1 (Yang & Leskovec, 2013)."""
    import scipy.sparse as sp
    Zp = sp.csc_matrix(np.asarray(Zp) > 0, dtype=np.float64)
    Zt = sp.csc_matrix(np.asarray(Zt) > 0, dtype=np.float64)
    sp_, st_ = np.asarray(Zp.sum(0)).ravel(), np.asarray(Zt.sum(0)).ravel()
    Zp, Zt = Zp[:, sp_ > 0], Zt[:, st_ > 0]
    sp_, st_ = sp_[sp_ > 0], st_[st_ > 0]
    if Zp.shape[1] == 0:
        return 0.0
    inter = np.asarray((Zp.T @ Zt).todense())
    f1 = 2 * inter / (sp_[:, None] + st_[None, :])
    return 0.5 * (f1.max(0).mean() + f1.max(1).mean())


def conductance(Z, A):
    import scipy.sparse as sp
    Zs = sp.csc_matrix(np.asarray(Z) > 0, dtype=np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    sizes = np.asarray(Zs.sum(0)).ravel()
    vol = Zs.T @ deg
    inside = np.asarray((Zs.multiply(A @ Zs)).sum(0)).ravel()
    out = np.where(vol > 0, (vol - inside) / np.maximum(vol, 1e-12), 1.0)
    return float(out @ sizes / max(sizes.sum(), 1))


def coverage(Z, A):
    import scipy.sparse as sp
    Zs = sp.csr_matrix(np.asarray(Z) > 0, dtype=np.float32)
    u, v = A.nonzero()
    shared = np.asarray(Zs[u].multiply(Zs[v]).sum(1)).ravel()
    return float((shared > 0).mean())


def modularity_overlap(Z, A):
    """Overlapping modularity with belonging coefficients 1/|C(v)| (Shen et al., 2009)."""
    import scipy.sparse as sp
    Zs = sp.csr_matrix(np.asarray(Z) > 0, dtype=np.float64)
    s = np.asarray(Zs.sum(1)).ravel()
    W = sp.diags(np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)) @ Zs
    deg = np.asarray(A.sum(1)).ravel()
    m2 = deg.sum()
    e = W.multiply(A @ W).sum()
    a = (np.asarray((W.T @ deg)).ravel() ** 2).sum() / m2
    return float((e - a) / m2)


def cluster_acc(y, yp):
    K = max(y.max(), yp.max()) + 1
    C = np.zeros((K, K))
    np.add.at(C, (yp, y), 1)
    r, c = linear_sum_assignment(-C)
    mp = dict(zip(r, c))
    yp2 = np.array([mp[v] for v in yp])
    return (yp2 == y).mean(), skm.f1_score(y, yp2, average='macro')


def disjoint_scores(y, yp, A):
    acc, f1 = cluster_acc(y, yp)
    K = yp.max() + 1
    Z = np.zeros((len(yp), K))
    Z[np.arange(len(yp)), yp] = 1
    return dict(nmi=skm.normalized_mutual_info_score(y, yp), ari=skm.adjusted_rand_score(y, yp), acc=acc, f1=f1,
                mod=modularity_overlap(Z, A), cond=conductance(Z, A))


def overlap_scores(Zt, Zp, A):
    Zp = (np.asarray(Zp) > 0).astype(np.float32)
    return dict(onmi=overlapping_nmi(Zp, Zt), f1=overlapping_f1(Zp, Zt), jac=symmetric_jaccard(Zp, Zt),
                cond=conductance(Zp, A), cov=coverage(Zp, A), mod=modularity_overlap(Zp, A),
                avg_memb=float(Zp.sum(1).mean()), k_used=int((Zp.sum(0) > 0).sum()))
