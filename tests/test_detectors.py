"""Stage 2 detectors: ports against the authors' code, and the wrappers on graphs with a known answer."""
import importlib.util, pathlib, sys
import numpy as np, scipy.sparse as sp, torch, networkx as nx
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from models.detectors import detect, adjacency, _dsf, _dynares_module

REF = ROOT / "third_party/ucode_repo_reference_only"


def _load(name):
    s = importlib.util.spec_from_file_location("ucode_ref_" + name, REF / f"{name}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def planted(seed=0, q=4, n=40, pin=.4, pout=.02):
    g = nx.planted_partition_graph(q, n, pin, pout, seed=seed); return np.array(g.edges(), np.int64), q * n


def test_ucode_port_matches_authors():
    """Same weights and inputs: the port (dsfocd_repo/ocd/recent.py) and the authors' OverlappingEncoder + Lossfunction
    give the same memberships, loss and gradients. B is built as in the authors' utils.get_B: (A - d d^T / 2m) / 4."""
    _, _, R = _dsf(); enc, lf = _load("OverlappingEncoder"), _load("Lossfunction"); E, N = planted(); A = adjacency(E, N); K, H = 6, 16
    X = sp.csr_matrix(np.random.default_rng(0).random((N, 10)) < .3, dtype=np.float32)
    from sklearn.preprocessing import normalize
    torch.manual_seed(0); port = R._UCoDeGCN(10, K, N, H); ref = enc.GCN(10, K, N, H); assert ref.load_state_dict(port.state_dict(), strict=False).missing_keys == ["bias"]   # the authors' extra bias is never used in forward
    Ad = A.toarray(); d = Ad.sum(1); B = torch.tensor((Ad - np.outer(d, d) / Ad.sum()) / 4, dtype=torch.float32); m = float(A.nnz)
    x = torch.tensor(normalize(X).toarray(), dtype=torch.float32); At = A.tolil(); At.setdiag(1); At = At.tocsr(); dd = np.asarray(At.sum(1)).ravel() ** -.5
    adj = torch.tensor((At.multiply(dd[:, None]).multiply(dd[None])).toarray(), dtype=torch.float32)
    for mod in (port, ref): mod.eval()                                   # RReLU is random in training mode
    Zr = ref(x[None], adj[None]); Zp = port(R.to_torch_sparse(normalize(X).astype(np.float32)), R.to_torch_sparse(R._sym_norm_selfloop(A)))
    assert torch.allclose(Zr[0], Zp, atol=1e-5)
    np.random.seed(3); lr_ = lf.loss_modularity_trace(Zr, B, K, K, m, "overlap"); lr_.backward()
    Atn = R.to_torch_sparse(A.astype(np.float32)); deg = torch.tensor(d, dtype=torch.float32); dz = deg @ Zp; Mod = (Zp.t() @ torch.sparse.mm(Atn, Zp) - torch.outer(dz, dz) / m) / 4
    np.random.seed(3); idx = np.random.permutation(K); lab = torch.cat([torch.full((1, K), .85), torch.ones(1, K)], 1)
    lp = torch.nn.BCEWithLogitsLoss(reduction="sum")(torch.cat([torch.diag(Mod[idx, :]) / m, torch.diag(Mod) / m]).unsqueeze(0), lab); lp.backward()
    assert abs(float(lr_) - float(lp)) < 1e-4 * max(1, abs(float(lp)))
    pp = dict(port.named_parameters())
    for n, a in ref.named_parameters():
        if n == "bias": assert a.grad is None; continue
        assert torch.allclose(a.grad, pp[n].grad, atol=1e-5, rtol=1e-3), n


def test_dynares_cpu_tensor_and_determinism():
    md = _dynares_module(); M = sp.random(30, 20, .2, format="csr", random_state=1, dtype=np.float32); assert np.allclose(md.to_sparse_tensor(M).to_dense().numpy(), M.toarray())
    E, N = planted(1, 3, 20); a, ia = detect("dynaresgcn", E, N, 3, seed=5, max_epochs=50); b, ib = detect("dynaresgcn", E, N, 3, seed=5, max_epochs=50)
    assert a.shape == (N, 3) and np.array_equal(ia["strengths"], ib["strengths"])


def test_classical_methods_on_known_graphs():
    E, N = planted(2, 4, 40, .5, .01); truth = np.repeat(np.arange(4), 40)
    for name in ("slpa", "oslom", "leiden"):
        S, _ = detect(name, E, N, 4, seed=0); S = S[:, S.sum(0) >= 3]
        assert S.shape[1] == 4, (name, S.sum(0)); assert all(len(set(truth[S[:, k]])) == 1 for k in range(4)), name
    g = nx.gnm_random_graph(300, 1500, seed=4); S, info = detect("oslom", np.array(g.edges()), 300, 0, seed=0)
    assert S.shape[1] == 1 and S.all(), "OSLOM should find no module in a random graph: one module holding everything"


def test_ucode_training_run_matches_authors_loop():
    """End to end: R.ucode for 20 epochs against the training loop of the authors' mainOUCODE.py (same seed, dense B)."""
    import random; _, _, R = _dsf(); enc, lf = _load("OverlappingEncoder"), _load("Lossfunction"); E, N = planted(3); A = adjacency(E, N); K = 5
    X = sp.csr_matrix(np.random.default_rng(1).random((N, 12)) < .3, dtype=np.float32); from sklearn.preprocessing import normalize
    port = R.ucode(A, X, K, seed=7, hid=16, epochs=20)
    torch.manual_seed(7); np.random.seed(7); random.seed(7); Ad = A.toarray(); d = Ad.sum(1); B = torch.tensor((Ad - np.outer(d, d) / Ad.sum()) / 4, dtype=torch.float32)
    At = A.tolil(); At.setdiag(1); At = At.tocsr(); dd = np.asarray(At.sum(1)).ravel() ** -.5; adj = torch.tensor((At.multiply(dd[:, None]).multiply(dd[None])).toarray(), dtype=torch.float32)[None]
    x = torch.tensor(normalize(X).toarray(), dtype=torch.float32)[None]; model = enc.GCN(12, K, N, 16); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(20): model.train(); opt.zero_grad(); Z = model(x, adj); loss = lf.loss_modularity_trace(Z, B, K, K, 2 * len(E), "overlap"); loss.backward(); opt.step()
    assert np.allclose(torch.sigmoid(Z)[0].detach().numpy(), port, atol=1e-3)
