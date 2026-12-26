"""Recent baselines, ported from the authors' official code so that they run on our data loaders and scale to
the MAG graphs. Each port keeps the original architecture, loss and post-processing; deviations that were
necessary for scale are listed in the docstrings and only change *how* a quantity is computed, not *what*.

  UCoDe     Moradan et al., Machine Learning 112 (2023)          https://github.com/AU-DIS/UCoDe (mainOUCODE.py)
  DGCluster Bhowmick et al., AAAI 2024                            https://github.com/pyrobits/DGCluster (main.py)
  DPCNCM    Jia et al., Chinese Physics B 34 (2025) 128901       https://github.com/Yuhan-Jia/Code-for-DPCNCM (MATLAB)
"""
import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.preprocessing import normalize
from scipy.sparse.linalg import eigsh
from scipy.special import logsumexp

from .models import to_torch_sparse


def _sym_norm_selfloop(A):
    A = A.tolil(); A.setdiag(1); A = A.tocsr().astype(np.float32)
    d = np.asarray(A.sum(1)).ravel()
    di = 1 / np.sqrt(d)
    return sp.diags(di) @ A @ sp.diags(di)


# =========================================================================================== UCoDe
class _UCoDeGCN(nn.Module):
    """OverlappingEncoder.GCN of the official code: fc -> A_hat -> SiLU -> BN(N) -> fc1 -> A_hat -> BN(N) -> RReLU.
    BatchNorm1d(num_features=N) on a (1, N, h) tensor normalises each node over its hidden channels; the same
    BN module is applied twice, exactly as in the original."""
    def __init__(self, in_ft, out_ft, nb_nodes, hid):
        super().__init__()
        self.fc = nn.Linear(in_ft, hid, bias=True)
        self.fc1 = nn.Linear(hid, out_ft, bias=False)
        self.batch = nn.BatchNorm1d(num_features=nb_nodes)
        self.act, self.act1 = nn.SiLU(), nn.RReLU()
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight.data, gain=2.0)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def forward(self, x, adj):
        h = torch.sparse.mm(x, self.fc.weight.t()) + self.fc.bias if x.is_sparse else self.fc(x)
        h = torch.sparse.mm(adj, h)
        h = self.batch(self.act(h).unsqueeze(0)).squeeze(0)
        h = torch.sparse.mm(adj, self.fc1(h))
        h = self.act1(self.batch(h.unsqueeze(0)).squeeze(0))
        return h


def ucode(A, X, K, seed=0, variant='X', hid=128, epochs=500, lr=1e-3, wd=1e-3, alpha=0.85):
    """UCoDe (overlapping setting of mainOUCODE.py). Loss: Lossfunction.loss_modularity_trace(..., 'overlap'),
    i.e. BCE-with-logits between the diagonal of Z^T B Z / m (label 1) and of a row-shuffled copy (label alpha).
    Deviation for scale only: Z^T B Z is computed as (Z^T A Z - (d^T Z)^T (d^T Z) / 2m) / 4 instead of
    materialising the dense N x N matrix B = (A - d d^T / 2m) / 4 (identical value). Returns soft memberships."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    N = A.shape[0]
    if variant == 'X':
        xin = sp.csr_matrix(normalize(X))
    else:  # 'G' in the original concatenates normalised X and A
        xin = sp.hstack([normalize(X), normalize(A)]).tocsr()
    x = to_torch_sparse(xin.astype(np.float32))
    adj = to_torch_sparse(_sym_norm_selfloop(A))
    At = to_torch_sparse(A.astype(np.float32))
    deg = torch.from_numpy(np.asarray(A.sum(1)).ravel().astype(np.float32))
    m = float(A.nnz)  # 2|E|, as m = 2*len(edges) in the original
    net = _UCoDeGCN(xin.shape[1], K, N, hid)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    bce = nn.BCEWithLogitsLoss(reduction='sum')
    labels = torch.cat([torch.full((1, K), alpha), torch.ones(1, K)], 1)
    Z = None
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        Z = net(x, adj)
        dz = deg @ Z
        Mod = (Z.t() @ torch.sparse.mm(At, Z) - torch.outer(dz, dz) / m) / 4.0
        idx = np.random.permutation(K)
        same = torch.diag(Mod) / m
        diff = torch.diag(Mod[idx, :]) / m
        loss = bce(torch.cat([diff, same]).unsqueeze(0), labels)
        loss.backward(); opt.step()
    return torch.sigmoid(Z).detach().numpy()  # thresholded at 0.9 in the original


# =========================================================================================== DGCluster
class _DGCGNN(nn.Module):
    """GNN of DGCluster main.py (base_model='gcn'): GCN(256)-SELU-drop-GCN(128)-SELU-drop-GCN(64),
    then x / sum(x), tanh^2, row-L2 normalisation."""
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.conv1, self.conv2, self.conv3 = GCNConv(in_dim, 256), GCNConv(256, 128), GCNConv(128, out_dim)

    def forward(self, x, ei):
        x = Fn.dropout(Fn.selu(self.conv1(x, ei)), training=self.training)
        x = Fn.dropout(Fn.selu(self.conv2(x, ei)), training=self.training)
        x = self.conv3(x, ei)
        x = x / x.sum()
        x = torch.tanh(x) ** 2
        return Fn.normalize(x)


def dgcluster(A, X, seed=0, epochs=300, lr=1e-3):
    """DGCluster with lam = 0 and alp = 0, i.e. the purely unsupervised modularity objective (lam > 0 uses
    ground-truth labels through the auxiliary loss, which is not allowed in our unsupervised protocol).
    Optimiser, scheduler, gradient clipping and loss follow main.py; the sample size equals the number of
    nodes as in the released code. Returns the 64-d embedding; clusters are formed with Birch afterwards."""
    from torch_geometric.utils import from_scipy_sparse_matrix
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    N = A.shape[0]
    x = torch.from_numpy(X.toarray().astype(np.float32)) if sp.issparse(X) else torch.as_tensor(X, dtype=torch.float32)
    ei, _ = from_scipy_sparse_matrix(A.tocoo())
    Ac = A.tocoo()
    At = torch.sparse_coo_tensor(torch.from_numpy(np.vstack([Ac.row, Ac.col]).astype(np.int64)),
                                 torch.from_numpy(Ac.data.astype(np.float64)), Ac.shape).coalesce()
    deg = torch.from_numpy(np.asarray(A.sum(1)).ravel()).double()
    num_edges = A.nnz / 2
    net = _DGCGNN(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.001, amsgrad=True)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1, total_iters=epochs)
    for _ in range(epochs):
        net.train(); opt.zero_grad()
        out = net(x, ei).double()
        # full-sample modularity: permuting all nodes (as the original does) leaves the value unchanged
        xx = torch.trace(out.t() @ torch.sparse.mm(At, out))
        y = ((out.t() @ deg) ** 2).sum() / (2 * num_edges)
        loss = -((xx - y) / (2 * num_edges))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
        opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        return net(x, ei).numpy()


def birch_clusters(emb, threshold=0.5, n_clusters=None):
    from sklearn.cluster import Birch
    y = Birch(n_clusters=n_clusters, threshold=threshold).fit_predict(emb)
    Z = np.zeros((len(y), y.max() + 1), dtype=np.float32)
    Z[np.arange(len(y)), y] = 1
    return Z


# =========================================================================================== DPCNCM
def _topology_embedding(A, t):
    """Smallest non-trivial generalised eigenvectors of (L, D), computed as the leading eigenvectors of the
    normalised adjacency D^-1/2 A D^-1/2 (L x = lam D x  <=>  N y = (1 - lam) y, x = D^-1/2 y)."""
    d = np.asarray(A.sum(1)).ravel().astype(np.float64)
    d[d == 0] = 1
    di = 1 / np.sqrt(d)
    Nm = sp.diags(di) @ A.astype(np.float64) @ sp.diags(di)
    vals, vecs = eigsh(Nm, k=t + 1, which='LA', v0=np.ones(A.shape[0]))
    order = np.argsort(-vals)
    Y = vecs[:, order[1:t + 1]]
    return Y * di[:, None]


def _attribute_embedding(S, k):
    """Spectral embedding of the attribute similarity W = S_n S_n^T, S_n column-standardised (MATLAB normalize).
    The leading eigenvectors are obtained from a truncated SVD of S_n (W is never formed). The released script
    sorts W's eigenvalues in ascending order, which, whenever N exceeds the number of attributes, selects
    directions of W's null space; we use the leading (informative) eigenvectors, the standard choice."""
    S = S.toarray() if sp.issparse(S) else np.asarray(S)
    S = S[:, S.sum(0) != 0].astype(np.float64)
    S = (S - S.mean(0)) / (S.std(0, ddof=1) + 1e-12)
    from sklearn.utils.extmath import randomized_svd
    U, s, _ = randomized_svd(S, n_components=min(k + 1, S.shape[1] - 1), random_state=0)
    return U[:, 1:k + 1]


def _cca_consensus(XA, XS, l, order='asc'):
    t, k = XA.shape[1], XS.shape[1]
    M = np.block([[XA.T @ XA, XA.T @ XS], [XS.T @ XA, XS.T @ XS]])
    Kb = np.block([[XA.T @ XA, np.zeros((t, k))], [np.zeros((k, t)), XS.T @ XS]])
    from scipy.linalg import eig
    w, V = eig(M, Kb + 1e-10 * np.eye(t + k))
    w = np.real(w); V = np.real(V)
    idx = np.argsort(w) if order == 'asc' else np.argsort(-w)  # 'asc' = released getEmbeddingMatrix.m
    P = V[:, idx[1:l + 1]] if order == 'asc' else V[:, idx[:l]]
    return np.hstack([XA, XS]) @ P


def _rho_delta_cs(Xe, dc, chunk=2048):
    """ComputeRhoAndDelta.m: rho_i = sum_j exp(D_ij / dc), delta_i = min distance to a denser node (else max).
    rho is kept in log-space (identical ordering, no overflow). Returns log(rho * delta) used for ranking."""
    n = Xe.shape[0]
    sq = (Xe ** 2).sum(1)
    logrho = np.empty(n)
    for a in range(0, n, chunk):
        D = np.sqrt(np.maximum(sq[a:a + chunk, None] + sq[None, :] - 2 * Xe[a:a + chunk] @ Xe.T, 0))
        logrho[a:a + chunk] = logsumexp(D / dc, axis=1)
    delta = np.empty(n)
    for a in range(0, n, chunk):
        D = np.sqrt(np.maximum(sq[a:a + chunk, None] + sq[None, :] - 2 * Xe[a:a + chunk] @ Xe.T, 0))
        higher = logrho[None, :] > logrho[a:a + chunk, None]
        Dm = np.where(higher, D, np.inf)
        mn = Dm.min(1)
        mx = D.max(1)
        delta[a:a + chunk] = np.where(np.isfinite(mn), mn, mx)
    return logrho + np.log(delta + 1e-300)


def dpcncm(A, X, K, t=7, k=7, l=7, dc=0.2, order='asc', max_iter=100, eps=1e-3, w=(0.33, 0.33, 0.33), Delta=1.0, m=2):
    """DPCNCM (main_real.m): consensus embedding (topology + attributes, CCA), density-peak initial centres
    (top-K by rho * delta; K given as for all methods), neutrosophic C-means, then the released assignment rule
    (argmax over [T, I, F]; nodes whose maximum is the indeterminacy I are attached to their top community,
    nodes whose maximum is F are left unassigned). Deterministic."""
    XA = _topology_embedding(A, t)
    XS = _attribute_embedding(X, k)
    Xe = _cca_consensus(XA, XS, l, order)
    logcs = _rho_delta_cs(Xe, dc)
    centers = Xe[np.argsort(-logcs)[:K]].copy()
    n, C = Xe.shape[0], K
    w1, w2, w3 = w
    p = -2 / (m - 1)

    def dist(P, Q):
        return np.sqrt(np.maximum((P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None, :] - 2 * P @ Q.T, 0))

    # initialisation (as in main_real.m)
    D0 = dist(Xe, centers)
    T = 1 / (D0 + 1e-6)
    srt = np.argsort(D0, 1)
    mid = (centers[srt[:, 0]] + centers[srt[:, 1]]) / 2
    I = 1 / (np.sqrt(((Xe - mid) ** 2).sum(1)) + 1e-6)
    rs = T.sum(1) + I
    T, I = T / rs[:, None], I / rs
    Fo = 0.5 * np.ones(n)
    Tprev = None
    for it in range(max_iter):
        if it > 0:
            Wt = (w1 * T) ** m
            centers = (Wt.T @ Xe) / (Wt.sum(0)[:, None] + 1e-300)
        D = dist(Xe, centers)
        zero = D.min(1) == 0
        srt = np.argsort(D, 1)
        cbar = (centers[srt[:, 0]] + centers[srt[:, 1]]) / 2
        dbar = np.sqrt(((Xe - cbar) ** 2).sum(1))
        Dz = np.where(D == 0, 1e-300, D)
        Kc = 1 / ((Dz ** p).sum(1) / w1 + np.maximum(dbar, 1e-300) ** p / w2 + Delta ** p / w3)
        T = (Kc / w1)[:, None] * Dz ** p
        srtT = np.argsort(T, 1)  # ascending, as in the released code
        cbar2 = (centers[srtT[:, 0]] + centers[srtT[:, 1]]) / 2
        I = (Kc / w2) * np.maximum(np.sqrt(((Xe - cbar2) ** 2).sum(1)), 1e-300) ** p
        Fo = (Kc / w3) * Delta ** p
        if zero.any():
            j = D[zero].argmin(1)
            T[zero] = 0; T[np.where(zero)[0], j] = 1; I[zero] = 0; Fo[zero] = 0
        if Tprev is not None and np.linalg.norm(T - Tprev) < eps:
            break
        Tprev = T.copy()
    TM = np.hstack([T, I[:, None], Fo[:, None]])
    lab = TM.argmax(1)
    Z = np.zeros((n, C), dtype=np.float32)
    rows = np.where(lab < C)[0]
    Z[rows, lab[rows]] = 1
    rows = np.where(lab == C)[0]
    Z[rows, T[rows].argmax(1)] = 1
    return Z
