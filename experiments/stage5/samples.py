"""Stage 5 (draft): connected samples of the full Amazon and DBLP networks, grown from labelled communities.
Protocol draft: docs/21_stage5_protocol.md. Source files: data/raw/snap (already downloaded, unchanged)."""
import functools, gzip, pathlib
import numpy as np, scipy.sparse as sp
RAW = pathlib.Path(__file__).resolve().parents[2] / "data/raw/snap"


@functools.lru_cache(2)
def network(name):
    """Adjacency of the full network and its top-5000 labelled communities with 3 to 100 members (no duplicates)."""
    E = np.loadtxt(gzip.open(RAW / f"com-{name}.ungraph.txt.gz", "rt"), dtype=np.int64); C = sorted({tuple(sorted(map(int, l.split()))) for l in gzip.open(RAW / f"com-{name}.top5000.cmty.txt.gz", "rt")}); C = [c for c in C if 3 <= len(c) <= 100]
    N = int(max(E.max(), max(map(max, C)))) + 1; A = sp.csr_matrix((np.ones(len(E), np.int32), (E[:, 0], E[:, 1])), (N, N)); T = sp.csr_matrix((np.ones(sum(map(len, C)), np.int32), (np.repeat(np.arange(len(C)), list(map(len, C))), np.concatenate(C))), (len(C), N)); return (A + A.T).tocsr(), T


def sample(name, rep, target=1000, seed=20261230, blocked=None):
    """Start from a random labelled community; keep adding a random one among the nearest (hop distance in the full network),
    with the nodes of one shortest path to it, until 'target' nodes. Returns edges, N, the labelled communities lying
    completely inside, and the original node ids. Nodes in 'blocked' (boolean) are never used."""
    A, T = network(name); rng = np.random.default_rng([seed, dict(amazon=1, dblp=2)[name], rep]); N = A.shape[0]; s = np.zeros(N, bool); free = np.ones(N, bool) if blocked is None else ~blocked; used = np.asarray(T @ (~free).astype(np.int32)).ravel() > 0
    def add(k): s[T.indices[T.indptr[k]:T.indptr[k + 1]]] = True; used[k] = True
    add(int(rng.choice(np.where(~used)[0])))
    while s.sum() < target:
        rings = [s.copy()]; seen = s.copy()
        while True:                                                                  # rings of nodes at hop 0, 1, 2, ...
            q = np.where(~used & (T @ rings[-1].astype(np.int32) > 0))[0]
            if len(q): break
            new = (A @ rings[-1].astype(np.int32) > 0) & ~seen & free
            if not new.any() or len(rings) > 30: raise RuntimeError("region ends before the wanted size")
            seen |= new; rings.append(new)
        k = int(rng.choice(q)); c = T.indices[T.indptr[k]:T.indptr[k + 1]]; v = int(rng.choice(c[rings[-1][c]])); add(k)
        for r in rings[-2:0:-1]: b = A.indices[A.indptr[v]:A.indptr[v + 1]]; v = int(rng.choice(b[r[b]])); s[v] = True      # walk back to the sample
    B = A[s][:, s]; n, lab = sp.csgraph.connected_components(B); g = lab == np.bincount(lab).argmax(); ids = np.where(s)[0][g]; e = np.argwhere(np.triu(B[g][:, g].toarray(), 1)); L = T[:, ids]; full = np.asarray(L.sum(1)).ravel() == np.asarray(T.sum(1)).ravel()
    return e.astype(np.int64), len(ids), L[full].toarray().astype(bool).T, ids
