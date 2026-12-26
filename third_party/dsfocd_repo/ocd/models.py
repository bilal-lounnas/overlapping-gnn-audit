import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.preprocessing import normalize
from sklearn.mixture import GaussianMixture

torch.set_num_threads(2)


# ----------------------------------------------------------------------------- utilities
def to_torch_sparse(M):
    M = M.tocoo().astype(np.float32)
    idx = torch.from_numpy(np.vstack([M.row, M.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(M.data), M.shape).coalesce()


def sym_norm(A, self_loops=True):
    A = A.tocsr().astype(np.float32)
    if self_loops:
        A = A + sp.eye(A.shape[0], dtype=np.float32, format='csr')
    d = np.asarray(A.sum(1)).ravel()
    di = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return sp.diags(di) @ A @ sp.diags(di)


def structural_encoding(A, dim=128, order=3, weights=None, seed=0):
    """Random-projection structural encoding (FastRP-style, Chen et al. 2019).
    S = sum_k w_k * P^k R, P = D^-1 A, R a very sparse random projection. Cost O(order * |E| * dim)."""
    if weights is None:
        weights = [0.0] + [1.0] * order
    rng = np.random.default_rng(seed)
    N = A.shape[0]
    s = 3.0
    R = rng.choice([np.sqrt(s), 0.0, -np.sqrt(s)], size=(N, dim), p=[1 / (2 * s), 1 - 1 / s, 1 / (2 * s)])
    R = R.astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel()
    P = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    # degree-based reweighting of projections, beta=-0.5 (FastRP default)
    L = sp.diags(np.power(np.maximum(deg, 1) / max(deg.sum(), 1) * N, -0.5).astype(np.float32))
    cur = R
    S = weights[0] * R
    for k in range(1, order + 1):
        cur = P @ cur
        S = S + weights[k] * (L @ cur)
    S = normalize(S)  # row-l2
    return S.astype(np.float32)


# ----------------------------------------------------------------------------- encoders
class SparseLinear(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.W = nn.Parameter(torch.empty(din, dout))
        self.b = nn.Parameter(torch.zeros(dout))
        nn.init.xavier_uniform_(self.W)

    def forward(self, x):
        if x.is_sparse:
            return torch.sparse.mm(x, self.W) + self.b
        return x @ self.W + self.b


class GCNEncoder(nn.Module):
    """2-layer GCN as in NOCD (Shchur & Guennemann, 2019)."""
    def __init__(self, din, hid, K, dropout=0.5, bn=True):
        super().__init__()
        self.l1 = SparseLinear(din, hid)
        self.l2 = SparseLinear(hid, K)
        self.bn = nn.BatchNorm1d(hid, affine=False, track_running_stats=False) if bn else nn.Identity()
        self.dropout = dropout

    def forward(self, x, adj, edge_index=None):
        if not x.is_sparse:
            x = Fn.dropout(x, self.dropout, self.training)
        h = torch.sparse.mm(adj, self.l1(x))
        h = self.bn(Fn.relu(h))
        h = Fn.dropout(h, self.dropout, self.training)
        return torch.sparse.mm(adj, self.l2(h))


class AttnConv(nn.Module):
    """Multi-head additive attention convolution (GAT, Velickovic et al., 2018; optional GATv2 scoring,
    Brody et al., 2022), self-loops included, aggregation via per-head sparse products."""
    def __init__(self, din, dout, heads=4, concat=True, neg_slope=0.2, attn_drop=0.0, v2=False):
        super().__init__()
        self.v2 = v2
        self.att_r = nn.Parameter(torch.empty(1, heads, dout))
        nn.init.xavier_uniform_(self.att_r)
        self.heads, self.dout, self.concat = heads, dout, concat
        self.Wl = nn.Linear(din, heads * dout, bias=False)
        self.Wr = nn.Linear(din, heads * dout, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, dout))
        self.bias = nn.Parameter(torch.zeros(heads * dout if concat else dout))
        nn.init.xavier_uniform_(self.Wl.weight)
        nn.init.xavier_uniform_(self.Wr.weight)
        nn.init.xavier_uniform_(self.att)
        self.neg_slope, self.attn_drop = neg_slope, attn_drop
        self.last_alpha = None

    def forward(self, x, edge_index):
        src, dst = edge_index
        N = x.shape[0]
        H, C = self.heads, self.dout
        xl = self.Wl(x).view(N, H, C)
        if self.v2:
            xr = self.Wr(x).view(N, H, C)
            e = Fn.leaky_relu(xl[src] + xr[dst], self.neg_slope)
            logit = (e * self.att).sum(-1)  # [E, H]
        else:
            # GAT (v1) additive attention: scores decompose per node -> O(|E| H) memory, scales to 10^6 edges
            sl = (xl * self.att).sum(-1)
            sr = (xl * self.att_r).sum(-1)
            logit = Fn.leaky_relu(sl[src] + sr[dst], self.neg_slope)
        # segment softmax over incoming edges of dst
        mx = torch.full((N, H), -1e30).scatter_reduce(0, dst[:, None].expand(-1, H), logit, 'amax', include_self=True)
        ex = torch.exp(logit - mx[dst])
        den = torch.zeros(N, H).index_add_(0, dst, ex)
        alpha = ex / (den[dst] + 1e-16)
        self.last_alpha = alpha.detach()
        alpha = Fn.dropout(alpha, self.attn_drop, self.training)
        idx = torch.stack([dst, src])
        outs = [torch.sparse.mm(torch.sparse_coo_tensor(idx, alpha[:, h], (N, N)), xl[:, h, :]) for h in range(H)]
        out = torch.stack(outs, 1)
        out = out.reshape(N, H * C) if self.concat else out.mean(1)
        return out + self.bias


class AttnEncoder(nn.Module):
    """AOCD-style encoder (Sismanis et al., FGCS 2025): NOCD with graph-attention aggregation.
    Sparse input projection -> multi-head GATConv (Velickovic et al., 2018; PyTorch Geometric) -> BN -> GATConv -> K."""
    def __init__(self, din, hid, K, heads=4, dropout=0.5, bn=True):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.inp = SparseLinear(din, hid)
        self.c1 = GATConv(hid, hid // heads, heads=heads, concat=True, add_self_loops=False)
        self.c2 = GATConv(hid, K, heads=1, concat=False, add_self_loops=False)
        self.bn = nn.BatchNorm1d(hid, affine=False, track_running_stats=False) if bn else nn.Identity()
        self.dropout = dropout

    def forward(self, x, adj, edge_index):
        h = self.inp(x)
        h = Fn.dropout(h, self.dropout, self.training)
        h = self.bn(Fn.relu(self.c1(h, edge_index)))
        h = Fn.dropout(h, self.dropout, self.training)
        return self.c2(h, edge_index)


class HybridEncoder(nn.Module):
    """Proposed: GCN propagation channel + attention channel fused by a learned per-node gate.
    The gate lets the model fall back to isotropic (GCN) smoothing on homophilous neighbourhoods and to
    anisotropic (attention) aggregation where neighbourhoods are mixed, i.e. at community boundaries."""
    def __init__(self, din, hid, K, heads=4, dropout=0.5, bn=True):
        super().__init__()
        self.inp = SparseLinear(din, hid)
        self.att = AttnConv(hid, hid // heads, heads=heads, concat=True)
        self.gate = nn.Linear(2 * hid, 1)
        self.l2 = nn.Linear(hid, K)
        self.bn = nn.BatchNorm1d(hid, affine=False, track_running_stats=False) if bn else nn.Identity()
        self.dropout = dropout
        self.last_gate = None

    def forward(self, x, adj, edge_index):
        h = self.inp(x)
        h = Fn.dropout(h, self.dropout, self.training)
        hg = torch.sparse.mm(adj, h)
        ha = self.att(h, edge_index)
        g = torch.sigmoid(self.gate(torch.cat([hg, ha], 1)))
        self.last_gate = g.detach()
        h = g * ha + (1 - g) * hg
        h = self.bn(Fn.relu(h))
        h = Fn.dropout(h, self.dropout, self.training)
        return torch.sparse.mm(adj, self.l2(h))


class GatedFusionEncoder(nn.Module):
    """Proposed dual-view encoder. The attribute view X and the structural view S are embedded by separate
    projections, propagated once over the graph, and fused per node and per channel by a learned gate
        g_v = sigmoid(W_g [h_v^X || h_v^S] + b_g),  h_v = g_v * h_v^X + (1 - g_v) * h_v^S.
    The gate lets every node decide how much to trust its (possibly uninformative) attributes versus its
    position in the graph; a second propagation produces the K non-negative community strengths."""
    def __init__(self, dx, ds, hid, K, dropout=0.5, bn=True, fusion='gate'):
        super().__init__()
        self.fusion = fusion
        self.alpha = nn.Parameter(torch.zeros(1))
        self.px = SparseLinear(dx, hid)
        self.ps = nn.Linear(ds, hid)
        self.gate = nn.Linear(2 * hid, hid)
        self.l2 = nn.Linear(hid, K)
        self.bn = nn.BatchNorm1d(hid, affine=False, track_running_stats=False) if bn else nn.Identity()
        self.dropout = dropout
        self.last_gate = None

    def forward(self, xs, adj, edge_index=None):
        x, s = xs
        if not x.is_sparse:
            x = Fn.dropout(x, self.dropout, self.training)
        hx = torch.sparse.mm(adj, self.px(x))
        hs = torch.sparse.mm(adj, self.ps(Fn.dropout(s, self.dropout, self.training)))
        if self.fusion == 'gate':
            g = torch.sigmoid(self.gate(torch.cat([hx, hs], 1)))
        elif self.fusion == 'scalar':  # one global learned weight instead of node-wise gates
            g = torch.sigmoid(self.alpha).expand_as(hx)
        else:  # 'mean': fixed equal weighting
            g = torch.full_like(hx, 0.5)
        self.last_gate = g.detach()
        h = g * hx + (1 - g) * hs
        h = self.bn(Fn.relu(h))
        h = Fn.dropout(h, self.dropout, self.training)
        return torch.sparse.mm(adj, self.l2(h))


# ----------------------------------------------------------------------------- losses
class BerPo:
    """Bernoulli-Poisson edge likelihood (Zhou 2015; NOCD), balanced edges / non-edges."""
    def __init__(self, N, E):
        p = E / (N * N - N)
        self.eps = -np.log(1 - p)

    def batch(self, F, pos, neg):
        d = (F[pos[:, 0]] * F[pos[:, 1]]).sum(1)
        le = -torch.log(-torch.expm1(-self.eps - d)).mean()
        ln = (F[neg[:, 0]] * F[neg[:, 1]]).sum(1).mean()
        return 0.5 * (le + ln)

    def full(self, F, rows, cols):
        E = len(rows)
        N = F.shape[0]
        d = (F[rows] * F[cols]).sum(1)
        le = -torch.log(-torch.expm1(-self.eps - d)).sum()
        s = F.sum(0)
        ln = (s * s).sum() - (F * F).sum() - d.sum()
        nne = N * N - N - E
        return 0.5 * (le / E + ln / nne)


def soft_modularity(F, adj_t, deg_t, m2):
    """Relaxed modularity of normalised soft memberships, Q = tr(C^T B C)/2m, computed in O(|E| K)."""
    C = F / (F.sum(1, keepdim=True) + 1e-8)
    AC = torch.sparse.mm(adj_t, C)
    e = (C * AC).sum()
    dc = (deg_t[:, None] * C).sum(0)
    return (e - (dc * dc).sum() / m2) / m2


# ----------------------------------------------------------------------------- sampler
class EdgeSampler:
    def __init__(self, A, batch, seed=0):
        self.rows, self.cols = A.nonzero()
        self.A = A
        self.N = A.shape[0]
        self.batch = batch
        self.rng = np.random.default_rng(seed)

    def sample(self):
        i = self.rng.integers(0, len(self.rows), self.batch)
        pos = np.stack([self.rows[i], self.cols[i]], 1)
        cand = self.rng.integers(0, self.N, (2 * self.batch, 2))
        keep = (cand[:, 0] != cand[:, 1]) & (np.asarray(self.A[cand[:, 0], cand[:, 1]]).ravel() == 0)
        neg = cand[keep][:self.batch]
        return torch.from_numpy(pos.astype(np.int64)), torch.from_numpy(neg.astype(np.int64))


# ----------------------------------------------------------------------------- decoding
def decode_threshold(F, t=0.5):
    return (F > t).astype(np.float32)


def decode_gmm(F, min_size=2, seed=0, floor=0.5):
    """Proposed calibrated decoding: per community, fit a 2-component GMM on log1p of the positive
    membership strengths and assign nodes whose posterior for the high component exceeds 0.5.
    The resulting cut is never allowed above the Bernoulli-Poisson default `floor` (to avoid
    under-assignment) and nodes with no membership are attached to their argmax community."""
    N, K = F.shape
    Z = np.zeros_like(F, dtype=np.float32)
    thr = np.zeros(K)
    for c in range(K):
        f = F[:, c]
        pos = f[f > 1e-6]
        t = floor
        if len(pos) >= 10 and pos.std() > 1e-6:
            v = np.log1p(pos)[:, None]
            g = GaussianMixture(2, random_state=seed, n_init=1, reg_covar=1e-6).fit(v)
            hi = int(np.argmax(g.means_.ravel()))
            grid = np.linspace(v.min(), v.max(), 512)[:, None]
            post = g.predict_proba(grid)[:, hi]
            above = np.where(post > 0.5)[0]
            if len(above):
                t = min(float(np.expm1(grid[above[0], 0])), floor)
        thr[c] = t
        Z[:, c] = f > t
    empty = Z.sum(1) == 0
    strong = F.max(1) > 1e-6
    idx = np.where(empty & strong)[0]
    Z[idx, F[idx].argmax(1)] = 1
    return Z, thr


# ----------------------------------------------------------------------------- training
def prepare(g, inputs='x', se_dim=128, se_order=3, seed=0, se_scale=1.0):
    A, X = g['A'], g['X']
    if inputs == 'x|s':  # two separate views for the gated fusion encoder
        Xn = sp.csr_matrix(normalize(X)).astype(np.float32)
        dense = Xn.shape[1] <= 256 or Xn.nnz > 0.3 * Xn.shape[0] * Xn.shape[1]
        x = torch.from_numpy(Xn.toarray()) if dense else to_torch_sparse(Xn)
        s = torch.from_numpy(structural_encoding(A, se_dim, se_order, seed=seed))
        adj = to_torch_sparse(sym_norm(A))
        Aloop = (A + sp.eye(A.shape[0], format='csr')).tocoo()
        ei = torch.from_numpy(np.vstack([Aloop.col, Aloop.row]).astype(np.int64))
        return (x, s), adj, ei
    parts = []
    if 'x' in inputs:
        parts.append(sp.csr_matrix(normalize(X)))
    if 'a' in inputs:
        parts.append(sp.csr_matrix(normalize(A)))
    if 's' in inputs:
        parts.append(sp.csr_matrix(se_scale * structural_encoding(A, se_dim, se_order, seed=seed)))
    Xin = sp.hstack(parts).tocsr().astype(np.float32)
    dense = Xin.nnz > 0.3 * Xin.shape[0] * Xin.shape[1] or Xin.shape[1] <= 256
    x = torch.from_numpy(Xin.toarray()) if dense else to_torch_sparse(Xin)
    adj = to_torch_sparse(sym_norm(A))
    Aloop = (A + sp.eye(A.shape[0], format='csr')).tocoo()
    ei = torch.from_numpy(np.vstack([Aloop.col, Aloop.row]).astype(np.int64))  # src, dst
    return x, adj, ei


def train(g, encoder='gcn', inputs='x', hid=128, heads=4, lr=1e-3, wd=1e-2, dropout=0.5, max_epochs=500,
          batch=20000, lam_mod=0.0, eval_every=25, patience=10, seed=0, se_dim=128, se_order=3,
          prepared=None, verbose=False, full_batch_loss=False, se_scale=1.0, fusion='gate'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    A = g['A']
    N, K = A.shape[0], g['Z'].shape[1]
    t0 = time.time()
    x, adj, ei = prepared if prepared is not None else prepare(g, inputs, se_dim, se_order, seed, se_scale)
    t_prep = time.time() - t0
    if encoder == 'gated':
        net = GatedFusionEncoder(x[0].shape[1], x[1].shape[1], hid, K, dropout=dropout, fusion=fusion)
    else:
        din = x.shape[1]
        Enc = dict(gcn=GCNEncoder, attn=AttnEncoder, hybrid=HybridEncoder)[encoder]
        kw = {} if encoder == 'gcn' else dict(heads=heads)
        net = Enc(din, hid, K, dropout=dropout, **kw)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    dec = BerPo(N, A.nnz)
    sampler = EdgeSampler(A, min(batch, A.nnz), seed)
    rows, cols = A.nonzero()
    rows_t, cols_t = torch.from_numpy(rows.astype(np.int64)), torch.from_numpy(cols.astype(np.int64))
    if lam_mod > 0:
        adj_raw = to_torch_sparse(A)
        deg_t = torch.from_numpy(np.asarray(A.sum(1)).ravel().astype(np.float32))
        m2 = float(A.nnz)
    best, best_state, bad = np.inf, None, 0
    weights = [p for n, p in net.named_parameters() if 'bias' not in n and p.dim() > 1]
    hist = []
    t1 = time.time()
    epoch = 0
    for epoch in range(max_epochs + 1):
        if epoch % eval_every == 0:
            net.eval()
            with torch.no_grad():
                Fm = Fn.relu(net(x, adj, ei))
                vl = dec.full(Fm, rows_t, cols_t).item()
            hist.append((epoch, vl))
            if verbose:
                print(epoch, round(vl, 4))
            if vl < best:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.train()
        opt.zero_grad()
        Fm = Fn.relu(net(x, adj, ei))
        if full_batch_loss:
            loss = dec.full(Fm, rows_t, cols_t)
        else:
            pos, neg = sampler.sample()
            loss = dec.batch(Fm, pos, neg)
        if lam_mod > 0:
            loss = loss - lam_mod * soft_modularity(Fm, adj_raw, deg_t, m2)
        loss = loss + wd * 0.5 * sum((w ** 2).sum() for w in weights)
        loss.backward()
        opt.step()
    t_train = time.time() - t1
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        Fm = Fn.relu(net(x, adj, ei)).numpy()
    return dict(F=Fm, net=net, t_prep=t_prep, t_train=t_train, epochs=epoch, hist=hist,
                n_params=sum(p.numel() for p in net.parameters()))
