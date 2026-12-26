"""Stage 2 detectors behind one interface: detect(name, E, N, K, X, seed, **settings) -> (S, info).

S is a boolean (N, k) cover. Sources (third_party/DOWNLOADS.json has versions and checksums):
  nocd        models/nocd_adapter.py (authors' code, MIT)
  dynaresgcn  third_party/dynaresgcn_repo (authors' code, MIT). Run as in its run-deep.py; see _dynares below.
  ucode       ocd/recent.py of third_party/dsfocd_repo (MIT): a port of the authors' UCoDe, checked against the
              authors' files in tests/test_detectors.py. The authors' repository has no licence and is not imported here.
  dsfocd      third_party/dsfocd_repo (authors' code, MIT), default configuration of its run_main.py
  bigclam     ocd/baselines.py of third_party/dsfocd_repo (a BigCLAM-style re-implementation, not the SNAP original)
  slpa        written here from Xie, Szymanski and Liu (2011)
  oslom       third_party/oslom_build/oslom_undir.exe (authors' C++ code, GPL-2.0, built by build.sh)
  leiden      networkx.community.leiden_communities with modularity (its default, CPM with resolution 1, gives singletons)
Only how code is called and run on CPU with current libraries is changed; every such change is listed where it is made.
"""
import os; os.environ.setdefault("TQDM_DISABLE", "1")
import importlib.util, pathlib, random, subprocess, sys, tempfile, types
import numpy as np, scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]; TP = ROOT / "third_party"


def adjacency(E, N):
    A = sp.csr_matrix((np.ones(len(E), np.float32), (E[:, 0], E[:, 1])), (N, N)); return sp.csr_matrix(A + A.T)


def _torch(seed):
    import torch; torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); return torch


# ------------------------------------------------------------------------------------------------ DSF-OCD repository
def _dsf():
    if "ocd" not in sys.modules or not str(getattr(sys.modules["ocd"], "__file__", "")).startswith(str(TP / "dsfocd_repo")):
        sys.path.insert(0, str(TP / "dsfocd_repo"))
        import ocd.models, ocd.baselines, ocd.recent                      # noqa: F401  (models sets 2 threads at import)
        sys.path.remove(str(TP / "dsfocd_repo"))
    import torch; torch.set_num_threads(1); return sys.modules["ocd.models"], sys.modules["ocd.baselines"], sys.modules["ocd.recent"]


def _features(A, X):
    """Graphs without attributes get the adjacency matrix, as NOCD-G does."""
    return sp.csr_matrix(X, dtype=np.float32) if X is not None else A.astype(np.float32)


# ------------------------------------------------------------------------------------------------ DynaResGCN
_DYN = None


def _dynares_module():
    """models_deep.py of the authors, loaded under a private name. Changes, at load time only:
    - its 'from nocd.utils import to_sparse_tensor' is replaced by a CPU version of the same function;
    - networkx 3 removed to_scipy_sparse_matrix; a function with the same result (CSR matrix) is supplied."""
    global _DYN
    if _DYN is None:
        import torch, networkx as nx
        src = (TP / "dynaresgcn_repo/nocd/nn/models_deep.py").read_text(encoding="utf8").replace("from nocd.utils import to_sparse_tensor", "")
        m = types.ModuleType("dynaresgcn_models_deep")

        def to_sparse_tensor(M):
            c = sp.coo_matrix(M); return torch.sparse_coo_tensor(np.vstack([c.row, c.col]).astype(np.int64), c.data.astype(np.float32), c.shape).coalesce()
        nxs = types.SimpleNamespace(**{k: getattr(nx, k) for k in dir(nx) if not k.startswith("__")}); nxs.to_scipy_sparse_matrix = lambda g, nodelist=None: sp.csr_matrix(nx.to_scipy_sparse_array(g, nodelist))
        m.__dict__.update(to_sparse_tensor=to_sparse_tensor, nx=nxs); exec(compile(src.replace("import networkx as nx", ""), str(TP / "dynaresgcn_repo/nocd/nn/models_deep.py"), "exec"), m.__dict__)
        _DYN = m
    return _DYN


def _dynares(E, N, K, X, seed, layers=3, threshold=.5, hidden=128, lr=1e-3, weight_decay=1e-2, max_epochs=500, check=25, patience=10, batch=20000):
    """run-deep.py of the authors: X = identity (the -G variant) unless attributes are given, dropout 0, batch norm,
    graph augmented once with 2-hop neighbours, each layer with its own random dilation (d = 2), Bernoulli-Poisson
    decoder on the original graph, early stopping on the full loss every 25 epochs with patience 10, best model kept.
    Their sampler is NOCD's EdgeSampler; it is taken from the NOCD repository (identical file)."""
    torch = _torch(seed); import torch.nn.functional as F
    from sklearn.preprocessing import normalize
    import models.nocd_adapter  # noqa: F401  (puts NOCD's package on the path)
    import nocd
    md = _dynares_module(); A = adjacency(E, N); Xin = sp.csr_matrix(np.eye(N, dtype=np.float32)) if X is None else sp.csr_matrix(X, dtype=np.float32)
    x = md.to_sparse_tensor(normalize(Xin)); _, G = md.augment_graph_neighbors_with_degree(A, 2)
    gnn = md.GCNRes(x.shape[1], [hidden], K, batch_norm=True, dropout=0, layer_num=layers, g=G, d=2)
    dec = md.BerpoDecoder(N, A.nnz, balance_loss=True); opt = torch.optim.Adam(gnn.parameters(), lr=lr); sampler = nocd.sampler.EdgeSampler(A, batch, batch); val = np.inf
    stop = nocd.train.NoImprovementStopping(lambda: val, patience=patience); saver = nocd.train.ModelSaver(gnn)
    for epoch in range(max_epochs + 1):
        if epoch % check == 0:
            with torch.no_grad(): gnn.eval(); val = float(dec.loss_full(F.relu(gnn(x)), A))
            stop.next_step()
            if stop.should_save(): saver.save()
            if stop.should_stop(): break
        gnn.train(); opt.zero_grad(); loss = dec.loss_batch(F.relu(gnn(x)), *sampler[epoch]) + nocd.utils.l2_reg_loss(gnn, scale=weight_decay); loss.backward(); opt.step()
    saver.restore(); gnn.eval()
    with torch.no_grad(): Z = F.relu(gnn(x)).numpy()
    return Z > threshold, dict(epochs=epoch, strengths=Z)


# ------------------------------------------------------------------------------------------------ SLPA, OSLOM
def slpa(E, N, seed, T=100, r=.1):
    """Speaker-listener label propagation (Xie, Szymanski and Liu 2011): every node keeps a memory of labels; in each
    of T rounds, in random order, every listener receives one label from each neighbour, drawn from that neighbour's
    memory in proportion to frequency, and stores the most frequent received label (ties at random). Labels held with
    frequency below r are dropped. Communities nested in others are removed, as in the paper's post-processing."""
    rng = np.random.default_rng(seed); A = adjacency(E, N).tocsr(); mem = [[v] for v in range(N)]
    for _ in range(T):
        for v in rng.permutation(N):
            nb = A.indices[A.indptr[v]:A.indptr[v + 1]]
            if not len(nb): continue
            heard = [mem[u][rng.integers(len(mem[u]))] for u in nb]; lab, cnt = np.unique(heard, return_counts=True); mem[v].append(int(rng.choice(lab[cnt == cnt.max()])))
    com = {}
    for v in range(N):
        lab, cnt = np.unique(mem[v], return_counts=True)
        for l in lab[cnt / len(mem[v]) >= r]: com.setdefault(int(l), set()).add(v)
    sets = sorted({frozenset(c) for c in com.values()}, key=len, reverse=True); keep = [c for i, c in enumerate(sets) if not any(c < d for d in sets[:i])]
    S = np.zeros((N, len(keep)), bool)
    for k, c in enumerate(keep): S[list(c), k] = True
    return S, {}


def oslom(E, N, seed, extra=()):
    """OSLOM 2, undirected, unweighted null model (-uw), defaults otherwise (threshold 0.1, 10 runs, homeless nodes
    attached to modules unless -singlet). The first-level cover file tp is read. Runs in a temporary folder."""
    exe = TP / "oslom_build/oslom_undir.exe"
    with tempfile.TemporaryDirectory() as d:
        np.savetxt(os.path.join(d, "net.dat"), E, fmt="%d"); r = subprocess.run([str(exe), "-f", "net.dat", "-uw", "-seed", str(1 + seed % 2**30), *extra], cwd=d, capture_output=True, text=True, timeout=3600)
        if r.returncode: raise RuntimeError("OSLOM failed: " + r.stderr[-500:])
        mods, lines = [], open(os.path.join(d, "net.dat_oslo_files", "tp")).read().splitlines()
        for i, l in enumerate(lines):
            if l.startswith("#module"): mods.append(([int(x) for x in lines[i + 1].split()], float(l.split()[-1])))
    S = np.zeros((N, len(mods)), bool)
    for k, (m, _) in enumerate(mods): S[m, k] = True
    return S, dict(oslom_bs=[b for _, b in mods])


# ------------------------------------------------------------------------------------------------ one interface
def detect(name, E, N, K, X=None, seed=0, **kw):
    """S boolean (N, k) and info. K is ignored by slpa, oslom and leiden."""
    E = np.asarray(E, np.int64)
    if name == "nocd":
        from models.nocd_adapter import fit; Z, i = fit(E, N, K, X, seed=seed, **{k: v for k, v in kw.items() if k != "threshold"}); return Z > kw.get("threshold", .5), dict(epochs=i["epochs"], strengths=Z)
    if name == "dynaresgcn": return _dynares(E, N, K, X, seed, **kw)
    if name in ("ucode", "dsfocd", "bigclam"):
        M, Bl, R = _dsf(); _torch(seed); A = adjacency(E, N); Xf = _features(A, X)
        if name == "ucode": Z = R.ucode(A, Xf, K, seed, variant="X"); return Z > kw.get("threshold", .9), dict(strengths=Z)
        if name == "dsfocd":
            g = dict(A=A, X=Xf, Z=np.zeros((N, K), np.float32)); o = M.train(g, seed=seed, encoder="gated", inputs="x|s"); return o["F"] > kw.get("threshold", .5), dict(epochs=o["epochs"], strengths=o["F"])
        S, F = Bl.bigclam(A, K, seed); return S.astype(bool), dict(strengths=F)
    if name == "slpa": return slpa(E, N, seed, **kw)
    if name == "oslom": return oslom(E, N, seed, **kw)
    if name == "leiden":
        import networkx as nx; g = nx.Graph(); g.add_nodes_from(range(N)); g.add_edges_from(E.tolist()); C = nx.community.leiden_communities(g, seed=seed, metric="modularity")      # default metric is CPM
        S = np.zeros((N, len(C)), bool)
        for k, c in enumerate(C): S[list(c), k] = True
        return S, {}
    raise ValueError(name)
