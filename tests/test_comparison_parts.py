import pathlib, sys
import numpy as np, torch, scipy.sparse as sp, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from evaluation import metrics as m
from models import nocd_adapter as na
from algorithms.swap_test import swap_test
from algorithms.swap_test_fast import swap_test_fast
from algorithms.multiple_testing import step_up, harmonic
from data import generators as g

def test_onmi_equals_authors():
    r = np.random.default_rng(0)
    for _ in range(15):
        P, T = r.random((120, 6)) < r.random(6) * .5 + .02, r.random((120, 9)) < .2; T[:, 0] = P[:, 0]
        assert abs(m.onmi(P, T) - na.nocd.metrics.overlapping_nmi(P[:, P.any(0)].astype(float), T[:, T.any(0)].astype(float))) < 1e-9
    assert abs(m.onmi(P, P) - 1) < 1e-12 and m.onmi(np.zeros((120, 3), bool), T) == 0

def test_omega_by_hand():
    r = np.random.default_rng(1); P, T = r.random((40, 4)) < .3, r.random((40, 5)) < .3; iu = np.triu_indices(40, 1); a, b = (P.astype(int) @ P.T)[iu], (T.astype(int) @ T.T)[iu]
    o = (a == b).mean(); e = sum((a == j).mean() * (b == j).mean() for j in range(6)); assert abs(m.omega(P, T, 7) - (o - e) / (1 - e)) < 1e-9 and abs(m.omega(P, P) - 1) < 1e-9

def test_sparse_kernel_matches_torch():
    M = sp.random(50, 30, .2, random_state=0, format="csr", dtype=np.float32); x = torch.randn(30, 5, requires_grad=True); y = torch.randn(50, 5)
    ((na.Sparse(M) @ x) * y).sum().backward(); gr = x.grad.clone(); x.grad = None; D = torch.tensor(M.toarray()); ((D @ x) * y).sum().backward(); assert torch.allclose(gr, x.grad, atol=1e-5)

def test_heldout_loss_matches_authors_on_training_edges():
    r = np.random.default_rng(2); N = 60; E = g.logit_graph(N, 8, np.ones(N), np.zeros((N, 0), bool), [], r); Z = r.random((N, 4)).astype(np.float32); A = na.adjacency(E, N); dec = na.nocd.nn.BerpoDecoder(N, A.nnz, True)
    assert abs(na.heldout_loss(Z, dec.eps, E, np.zeros((0, 2), int)) - float(dec.loss_full(torch.tensor(Z), A))) < 1e-5

def test_truncation_keeps_decisions():
    for s in range(6):
        r = np.random.default_rng(s); N = 200; S = np.zeros((N, 5), bool)
        for k in range(5): S[r.choice(N, 40, False), k] = True
        E = g.logit_graph(N, 12, np.ones(N), S[:, :2], [1.2, .6], r); h = r.random(len(E)) < .2; a = swap_test(E[h], E[~h], S, 299, s); b = swap_test_fast(E[h], E[~h], S, 299, s, .05 / harmonic(5), threads=3)
        full = ~b["truncated"]; assert (a["p"][full] == b["p"][full]).all() and (a["p"][~full] >= b["p"][~full]).all() and (step_up(a["p"], .05) == step_up(b["p"], .05)).all()
