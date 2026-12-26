"""Phase-1 pilot on SYNTHETIC graphs (not a paper result).

Q1: does a NOCD-G-style model with the standard rule F_uk > 0.5 report communities on
    graphs that have none?
Q2: does a held-out-edge enrichment test + Benjamini-Hochberg remove them, and what
    does it cost in power on graphs with planted overlapping communities?
NOCD-G is re-implemented here from the paper (2-layer GCN, hidden 128, BN, dropout .5,
L2 1e-2, Adam 1e-3, balanced BP loss, rho=.5); it is NOT the authors' code.
"""
import sys, json, time, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, scipy.sparse as sp
from scipy.stats import binom
from scipy.optimize import linear_sum_assignment
import warnings; warnings.filterwarnings('ignore')
import torch, torch.nn as nn, torch.nn.functional as Fn

N, K = 1000, 10

def graph(kind, deg, rng):
    """er / cm: no communities (homogeneous / heavy-tailed degrees); planted: overlapping."""
    th = np.ones(N) if kind == "er" else np.minimum(rng.pareto(2.5, N) + 1, 10)
    Z = np.zeros((N, K), bool)
    if kind == "planted":
        Z[np.arange(N), rng.integers(K, size=N)] = True
        for u in np.where(rng.random(N) < .3)[0]:
            Z[u, rng.choice(np.where(~Z[u])[0])] = True
    shared = (Z.astype(float) @ Z.T)
    R = np.outer(th, th) * ((.25 + .75 * shared / .12) if kind == "planted" else 1.)
    iu = np.triu_indices(N, 1)
    p = R[iu]; p = np.minimum(p * deg * N / 2 / p.sum(), 1)
    e = rng.random(p.size) < p
    return np.stack([iu[0][e], iu[1][e]]), Z

def adj(e):
    A = sp.coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), (N, N)).tocsr()
    return A + A.T

class SpMM(torch.autograd.Function):
    """CSR product with explicit backward (COO autograd is ~10x slower on CPU).
    The sparsity pattern is symmetric, so M^T shares crow/col with values v[perm]."""
    @staticmethod
    def forward(ctx, crow, col, v, perm, W):
        ctx.s = (crow, col, v, perm)
        return torch.sparse_csr_tensor(crow, col, v, (len(crow)-1,)*2) @ W
    @staticmethod
    def backward(ctx, g):
        crow, col, v, perm = ctx.s
        return None, None, None, None, torch.sparse_csr_tensor(crow, col, v[perm], (len(crow)-1,)*2) @ g

def csr(M):
    M = sp.csr_matrix(M); M.sort_indices(); C = M.tocoo()
    perm = np.lexsort((C.row, C.col))       # k-th entry of M^T in CSR order
    return [torch.tensor(M.indptr, dtype=torch.int64), torch.tensor(M.indices, dtype=torch.int64),
            torch.tensor(M.data, dtype=torch.float32), torch.tensor(perm)]

def nocd(e, seed, max_ep=2000):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    A = adj(e); At = A + sp.eye(N); d = np.asarray(At.sum(1)).ravel()
    H = csr(sp.diags(d**-.5) @ At @ sp.diags(d**-.5))
    X = csr(At.multiply(1/np.sqrt(At.multiply(At).sum(1))))
    W1 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(N, 128)))
    W2 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(128, K)))
    bn = nn.BatchNorm1d(128, affine=False)
    opt = torch.optim.Adam([W1, W2], lr=1e-3)
    E = torch.tensor(e); m = e.shape[1]; nn_pairs = N*(N-1)/2 - m
    def fwd(tr):
        h = bn(torch.relu(SpMM.apply(*H, SpMM.apply(X[0], X[1], Fn.dropout(X[2], .5, tr), X[3], W1))))
        return torch.relu(SpMM.apply(*H, Fn.dropout(h, .5, tr) @ W2))
    def full(F):
        s = (F[E[0]]*F[E[1]]).sum(1)
        tot = ((F.sum(0)**2).sum() - (F**2).sum())/2
        return (-torch.log(-torch.expm1(-s - 1e-4))).mean() + (tot - s.sum())/nn_pairs
    best, bl, bad = None, 1e9, 0
    for ep in range(max_ep):
        bn.train(); opt.zero_grad()
        (full(fwd(True)) + 1e-2*(W1.pow(2).sum()+W2.pow(2).sum())).backward(); opt.step()
        if ep % 25 == 0:
            bn.eval()
            with torch.no_grad(): F = fwd(False); l = full(F).item()
            if l < bl - 1e-5: bl, best, bad = l, F.numpy().copy(), 0
            else: bad += 1
            if bad >= 10: break
    iu = np.triu_indices(N, 1)
    return best, float((best @ best.T)[iu].mean()), ep

def heldout(S, etr, ete, alpha=.1):
    """H0(u,k): u's held-out edges land in S_k in proportion to its (training) volume.
    Training neighbours of u cannot receive a held-out edge, so they are excluded."""
    A1, A2 = adj(etr), adj(ete)
    v = np.asarray(A1.sum(1)).ravel() + 1e-9
    s = S.astype(float)
    avail = v.sum() - v - A1 @ v
    inS = (v[:, None]*s).sum(0) - v[:, None]*s - A1 @ (v[:, None]*s)
    n = np.asarray(A2.sum(1)).ravel()
    T = A2 @ s
    P = binom.sf(T-1, n[:, None], np.clip(inS/avail[:, None], 0, 1))
    P[~S] = np.nan
    return bh(P, alpha), P

def bh(P, alpha):
    c = ~np.isnan(P); p = np.sort(P[c])
    if not p.size: return np.zeros_like(c)
    ok = np.where(p <= alpha*np.arange(1, p.size+1)/p.size)[0]
    return c & (np.nan_to_num(P, nan=2) <= (p[ok[-1]] if ok.size else -1))

def h(x):
    return np.where(x > 0, -x*np.log2(np.maximum(x, 1e-300)), 0)
def onmi(A, B):
    """McDaid et al. 2011, max-normalised overlapping NMI."""
    A, B = A[:, A.any(0)].astype(float), B[:, B.any(0)].astype(float)
    if not A.shape[1] or not B.shape[1]: return 0.
    n = len(A)
    def cond(A, B):
        d = A.T@B/n; a = A.mean(0)[:, None]; b = B.mean(0)[None]
        c01, c10 = b-d, a-d; c00 = 1-a-b+d
        J = h(d)+h(c01)+h(c10)+h(c00); hb = h(b)+h(1-b); ha = (h(a)+h(1-a)).ravel()
        C = np.where(h(d)+h(c00) >= h(c01)+h(c10), J-hb, np.inf)
        return np.minimum(C.min(1), ha).sum(), ha.sum()
    ab, ha = cond(A, B); ba, hb = cond(B, A)
    return float(.5*(ha-ab+hb-ba)/max(ha, hb, 1e-12))

def pr(S, Z):
    O = S.T.astype(float)@Z; i, j = linear_sum_assignment(-O); tp = O[i, j].sum()
    return float(tp/max(S.sum(), 1)), float(tp/Z.sum())

def job(a):
    kind, deg, seed = a; torch.set_num_threads(1)
    rng = np.random.default_rng(1000*seed + deg + 17*len(kind)); t = time.time()
    e, Z = graph(kind, deg, rng); out = []
    def rec(m, S, **kw):
        r = dict(graph=kind, deg=deg, seed=seed, method=m, frac_nodes=float(S.any(1).mean()),
                 n_memb=int(S.sum()), n_comm=int((S.sum(0) >= 3).sum()), **kw)
        if kind == "planted": r["prec"], r["rec"] = pr(S, Z); r["onmi"] = onmi(S, Z)
        out.append(r)
    F, dot, ep = nocd(e, seed)
    rec("nocd rho=.5", F > .5, mean_dot=dot, epochs=ep)
    R, _ = heldout(F > .5, e, e)   # deliberately naive: same edges fit and test
    rec("naive test, same edges", R)
    for eps in (.2, .5):
        te = rng.random(e.shape[1]) < eps
        F1, _, _ = nocd(e[:, ~te], seed); S = F1 > .5
        R, P = heldout(S, e[:, ~te], e[:, te]); p = P[~np.isnan(P)]
        rec(f"candidates eps={eps}", S)
        rec(f"held-out BH eps={eps}", R, p_le_05=float((p <= .05).mean()) if p.size else None)
    out[0]["sec"] = time.time()-t
    return out

if __name__ == "__main__":
    jobs = list(itertools.product(("er", "cm", "planted"), (10, 30), range(int(sys.argv[1]))))
    t = time.time()
    with ProcessPoolExecutor(5) as ex: rows = [r for o in ex.map(job, jobs) for r in o]
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
    g = {}
    for r in rows: g.setdefault((r["graph"], r["deg"], r["method"]), []).append(r)
    cols = ("frac_nodes", "n_comm", "n_memb", "mean_dot", "epochs", "p_le_05", "prec", "rec", "onmi", "sec")
    print("wall", round(time.time()-t)); print("graph deg method | " + " ".join(cols))
    for k, v in g.items():
        print(*k, "|", *(f"{np.mean([x[c] for x in v]):.3g}" if all(x.get(c) is not None for x in v) else "-" for c in cols))
