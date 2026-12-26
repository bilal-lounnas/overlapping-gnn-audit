"""Runs the authors' NOCD code (third_party/nocd_repo, unmodified) on CPU with current PyTorch.

Taken from the authors: GCN, BerpoDecoder, EdgeSampler, early stopping, and the training loop of interactive.ipynb
with its hyperparameters. Changed here, without altering the mathematics:
  - no CUDA; np.bool alias; sparse products use a CSR kernel with an explicit backward pass;
  - batches are drawn in-process with the same keys 0, 1, 2, ... the authors' DataLoader uses;
  - the saved best model is restored before thresholding (the notebook does so for its reported score).
"""
import pathlib, sys
import numpy as np, scipy.sparse as sp, torch, torch.nn.functional as F
if not hasattr(np, "bool"): np.bool = bool
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "third_party/nocd_repo"))
import nocd, nocd.nn.gcn as _g                                                  # noqa: E402

DEFAULTS = dict(hidden=128, weight_decay=1e-2, dropout=.5, lr=1e-3, max_epochs=500, check=25, patience=10, batch=20000, threshold=.5)


class _Spmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, x): ctx.M = M; return torch.from_numpy(M.m @ x.detach().numpy())
    @staticmethod
    def backward(ctx, g): return None, torch.from_numpy(ctx.M.t @ g.numpy())


class Sparse:
    """Minimal sparse matrix with '@' for torch tensors and dropout on its stored values."""
    def __init__(self, m): self.m = sp.csr_matrix(m, dtype=np.float32); self.t = self.m.T.tocsr(); self.shape = self.m.shape
    def __matmul__(self, x): return _Spmm.apply(self, x)
    def dropout(self, p):
        v = F.dropout(torch.from_numpy(self.m.data), p=p, training=True).numpy(); return Sparse(sp.csr_matrix((v, self.m.indices, self.m.indptr), self.shape))


_g.sparse_or_dense_dropout = lambda x, p=.5, training=True: (x.dropout(p) if training else x) if isinstance(x, Sparse) else F.dropout(x, p=p, training=training)
_g.to_sparse_tensor = lambda m, cuda=False: Sparse(m)


def row_l2(X): n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); return sp.diags(1 / np.maximum(n, 1e-12)) @ X


def adjacency(E, N): A = sp.csr_matrix((np.ones(len(E), np.float32), (E[:, 0], E[:, 1])), (N, N)); return sp.csr_matrix(A + A.T)


def fit(E, N, K, X=None, seed=0, init=None, **kw):
    """Returns (F, info): non-negative strengths (N, K) of the best saved model. info["state"] holds its weights.
    init=(state, columns) starts from those weights with only the given output columns (K must equal len(columns))."""
    h = DEFAULTS | kw; torch.manual_seed(seed); A = adjacency(E, N); x = Sparse(row_l2(sp.csr_matrix(X if X is not None else A)))
    gnn = nocd.nn.GCN(x.shape[1], [h["hidden"]], K, batch_norm=True, dropout=h["dropout"]); adj = gnn.normalize_adj(A); dec = nocd.nn.BerpoDecoder(N, A.nnz, balance_loss=True)
    if init is not None:
        st = {k: v.clone() for k, v in init[0].items()}; last = f"layers.{len(gnn.layers) - 1}."; c = torch.as_tensor(np.asarray(init[1]), dtype=torch.long)
        st[last + "weight"], st[last + "bias"] = st[last + "weight"][:, c], st[last + "bias"][c]; gnn.load_state_dict(st)
    opt = torch.optim.Adam(gnn.parameters(), lr=h["lr"]); sampler = nocd.sampler.EdgeSampler(A, h["batch"], h["batch"]); val = np.inf
    stop = nocd.train.NoImprovementStopping(lambda: val, patience=h["patience"]); saver = nocd.train.ModelSaver(gnn)
    for epoch in range(h["max_epochs"] + 1):
        if epoch % h["check"] == 0:
            with torch.no_grad(): gnn.eval(); val = float(dec.loss_full(F.relu(gnn(x, adj)), A))
            stop.next_step()
            if stop.should_save(): saver.save()
            if stop.should_stop(): break
        gnn.train(); opt.zero_grad(); loss = dec.loss_batch(F.relu(gnn(x, adj)), *sampler[epoch]) + nocd.utils.l2_reg_loss(gnn, scale=h["weight_decay"]); loss.backward(); opt.step()
    saver.restore(); gnn.eval()
    with torch.no_grad(): Z = F.relu(gnn(x, adj)).numpy()
    return Z, dict(epochs=epoch, best_loss=stop._best_value, eps=float(dec.eps), state={k: v.clone() for k, v in gnn.state_dict().items()})


def heldout_loss(Z, eps, C, B):
    """Authors' balanced loss with hidden edges as positives and all pairs outside B and C as negatives (exact)."""
    N = len(Z); d = lambda E: np.einsum("ij,ij->i", Z[E[:, 0]], Z[E[:, 1]]).astype(float); s = Z.sum(0, dtype=float); tot = (s @ s - (Z.astype(float) ** 2).sum()) / 2
    neg = (tot - d(B).sum() - d(C).sum()) / (N * (N - 1) / 2 - len(B) - len(C)); return float((-np.log(-np.expm1(-eps - d(C)))).mean() + neg) / 2
