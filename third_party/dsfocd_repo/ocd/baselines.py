"""Baselines, re-implemented / wrapped so every method runs on identical inputs and splits."""
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from scipy.sparse.linalg import eigsh

from .models import to_torch_sparse, sym_norm, GCNEncoder, EdgeSampler, BerPo


def _onehot(y, K=None):
    K = K or int(y.max()) + 1
    Z = np.zeros((len(y), K), dtype=np.float32)
    Z[np.arange(len(y)), y] = 1
    return Z


def _ig(A):
    import igraph as ig
    r, c = sp.triu(A, 1).nonzero()
    return ig.Graph(n=A.shape[0], edges=list(zip(r.tolist(), c.tolist())))


def louvain(A, seed=0, resolution=1.0):
    G = _ig(A)
    import random
    random.seed(seed)
    import igraph as ig
    ig.set_random_number_generator(random)
    y = np.array(G.community_multilevel(resolution=resolution).membership)
    return _onehot(y)


def leiden(A, seed=0, resolution=1.0):
    import leidenalg as la
    G = _ig(A)
    if resolution == 1.0:
        p = la.find_partition(G, la.ModularityVertexPartition, seed=seed)
    else:
        p = la.find_partition(G, la.RBConfigurationVertexPartition, seed=seed, resolution_parameter=resolution)
    return _onehot(np.array(p.membership))


def label_prop(A, seed=0):
    import random, igraph as ig
    random.seed(seed)
    ig.set_random_number_generator(random)
    y = np.array(_ig(A).community_label_propagation().membership)
    return _onehot(y)


def spectral_embedding(A, K, seed=0):
    L = sym_norm(A, self_loops=True)
    vals, vecs = eigsh(L, k=K, which='LA', v0=np.random.default_rng(seed).random(A.shape[0]))
    return normalize(vecs)


def spectral_kmeans(A, K, seed=0):
    U = spectral_embedding(A, K, seed)
    y = KMeans(K, n_init=10, random_state=seed).fit_predict(U)
    return _onehot(y, K)


def spectral_gmm_overlap(A, K, seed=0, tau=None, return_P=False):
    """Soft spectral clustering: GMM on spectral embedding, node joins every community with posterior >= 1/K * 2
    (i.e. twice the uniform level). A soft-clustering overlapping baseline in the spirit of mixture-based OCD."""
    U = spectral_embedding(A, K, seed)
    g = GaussianMixture(K, covariance_type='diag', random_state=seed, reg_covar=1e-4).fit(U)
    P = g.predict_proba(U)
    if return_P:
        return P
    return gmm_decode(P, K, tau)


def gmm_decode(P, K, tau=None):
    tau = min(0.5, 2.0 / K) if tau is None else tau
    Z = (P >= tau).astype(np.float32)
    Z[np.arange(len(P)), P.argmax(1)] = 1
    return Z


def kmeans_features(X, K, seed=0):
    Xn = normalize(X)
    if sp.issparse(Xn) and Xn.shape[1] > 512:
        from sklearn.decomposition import TruncatedSVD
        Xn = TruncatedSVD(min(256, Xn.shape[1] - 1), random_state=seed).fit_transform(Xn)
    elif sp.issparse(Xn):
        Xn = Xn.toarray()
    y = KMeans(K, n_init=10, random_state=seed).fit_predict(Xn)
    return _onehot(y, K)


def sgc_kmeans(A, X, K, hops=4, seed=0):
    """K-means on SGC-smoothed features (Wu et al., 2019; cf. AGC, Zhang et al., 2019)."""
    Xn = normalize(X)
    if sp.issparse(Xn) and Xn.shape[1] > 512:
        from sklearn.decomposition import TruncatedSVD
        Xn = TruncatedSVD(min(256, Xn.shape[1] - 1), random_state=seed).fit_transform(Xn)
    elif sp.issparse(Xn):
        Xn = Xn.toarray()
    P = sym_norm(A)
    H = Xn
    for _ in range(hops):
        H = P @ H
    y = KMeans(K, n_init=10, random_state=seed).fit_predict(normalize(H))
    return _onehot(y, K)


def _lmn_init(A, K, seed=0):
    """Locally-minimal-neighbourhood initialisation of BigCLAM (Yang & Leskovec, 2013): ego-nets whose
    conductance is lower than that of all neighbours' ego-nets seed the K communities."""
    rng = np.random.default_rng(seed)
    A = A.tocsr()
    N = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    vol_tot = deg.sum()
    E1 = A @ np.ones(N)
    cond = np.ones(N)
    for v in range(N):
        nb = np.append(A.indices[A.indptr[v]:A.indptr[v + 1]], v)
        vol = deg[nb].sum()
        inside = A[nb][:, nb].nnz
        cut = vol - inside
        den = min(vol, vol_tot - vol)
        cond[v] = cut / den if den > 0 else 1.0
    cond += 1e-9 * rng.random(N)
    lmin = [v for v in range(N) if all(cond[v] <= cond[u] for u in A.indices[A.indptr[v]:A.indptr[v + 1]])]
    lmin = sorted(lmin, key=lambda v: cond[v])
    seeds = lmin[:K]
    while len(seeds) < K:  # pad with random nodes
        seeds.append(int(rng.integers(N)))
    F = np.zeros((N, K), dtype=np.float32)
    for k, v in enumerate(seeds):
        nb = np.append(A.indices[A.indptr[v]:A.indptr[v + 1]], v)
        F[nb, k] = 1.0
    return F


def bigclam(A, K, seed=0, lr=0.05, epochs=1500, batch=20000):
    """BigCLAM (Yang & Leskovec, 2013) optimised with Adam on non-negative affiliation matrix,
    balanced edge / non-edge sampling, community threshold delta = sqrt(-log(1 - eps))."""
    torch.manual_seed(seed)
    N = A.shape[0]
    Fp = nn.Parameter(torch.from_numpy(_lmn_init(A, K, seed)))
    opt = torch.optim.Adam([Fp], lr=lr)
    dec = BerPo(N, A.nnz)
    smp = EdgeSampler(A, min(batch, A.nnz), seed)
    rows, cols = A.nonzero()
    rt, ct = torch.from_numpy(rows.astype(np.int64)), torch.from_numpy(cols.astype(np.int64))
    best, bestF = np.inf, None
    for ep in range(epochs):
        opt.zero_grad()
        pos, neg = smp.sample()
        loss = dec.batch(Fp, pos, neg)
        loss.backward()
        opt.step()
        with torch.no_grad():  # projected gradient: keep affiliations non-negative (as in BigCLAM)
            Fp.clamp_(min=0)
        if ep % 50 == 0:
            with torch.no_grad():
                v = dec.full(Fp, rt, ct).item()
            if v < best:
                best, bestF = v, Fp.detach().numpy().copy()
    eps = A.nnz / (N * N - N)
    delta = np.sqrt(-np.log(1 - eps))
    return (bestF > delta).astype(np.float32), bestF


def dmon(A, X, K, seed=0, hid=64, epochs=1000, lr=1e-3, collapse=1.0, dropout=0.5):
    """DMoN (Tsitsulin et al., JMLR 2023): GCN -> softmax assignments, spectral modularity + collapse reg."""
    torch.manual_seed(seed)
    Xn = normalize(X)
    x = to_torch_sparse(sp.csr_matrix(Xn))
    adj = to_torch_sparse(sym_norm(A))
    Araw = to_torch_sparse(A)
    deg = torch.from_numpy(np.asarray(A.sum(1)).ravel().astype(np.float32))
    m2 = float(A.nnz)
    N = A.shape[0]
    enc = GCNEncoder(Xn.shape[1], hid, hid, dropout=0.0, bn=False)
    head = nn.Linear(hid, K)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=lr)
    for ep in range(epochs):
        opt.zero_grad()
        h = Fn.selu(enc(x, adj))
        C = torch.softmax(head(Fn.dropout(h, dropout, True)), 1)
        AC = torch.sparse.mm(Araw, C)
        dC = deg @ C
        mod = ((C * AC).sum() - (dC * dC).sum() / m2) / m2
        col = torch.norm(C.sum(0)) / N * np.sqrt(K) - 1
        loss = -mod + collapse * col
        loss.backward()
        opt.step()
    with torch.no_grad():
        h = Fn.selu(enc(x, adj))
        C = torch.softmax(head(h), 1).numpy()
    return _onehot(C.argmax(1), K), C
