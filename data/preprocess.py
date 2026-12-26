"""Raw files -> data/processed/<name>.npz (edges, labels, attributes) plus a validation report.

Rules: undirected, no loops, no repeated edges; isolated nodes removed; overlapping labels kept as they are.
Pickled fields of the raw files are never loaded. SNAP graphs: induced subgraph on the nodes of the
top-5,000 communities; nodes isolated in it are removed; communities left with fewer than 3 nodes are dropped.
"""
import gzip, hashlib, json, pathlib, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
D = pathlib.Path(__file__).resolve().parent; RAW, OUT = D / "raw", D / "processed"
# NOCD paper, Table 3: nodes, edges, attributes, communities (rounded as printed)
PAPER = dict(fb_348=(224, 3200, 21, 14), fb_414=(150, 1700, 16, 7), fb_686=(168, 1600, 9, 14), fb_698=(61, 270, 6, 13), fb_1684=(786, 14000, 15, 17),
             fb_1912=(747, 30000, 29, 46), mag_cs=(22000, 96800, 7800, 18), mag_chem=(35400, 157400, 4900, 14), mag_med=(63300, 810300, 5500, 17), mag_eng=(14900, 49300, 4800, 16))
SNAP = dict(dblp=(317080, 1049866), amazon=(334863, 925872))

def csr(z, k): return sp.csr_matrix((z[k + ".data"], z[k + ".indices"], z[k + ".indptr"]), z[k + ".shape"])

def canon(A):
    asym = int(abs(A - A.T).nnz); loops = int((A.diagonal() != 0).sum()); A = ((A + A.T) != 0).tocsr(); A.setdiag(False); A.eliminate_zeros()
    return A, asym, loops

def finish(name, A, Z, X, rep):
    keep = np.asarray(A.sum(1)).ravel() > 0; A = A[keep][:, keep]; Z = sp.csr_matrix(Z)[keep]; X = None if X is None else sp.csr_matrix(X)[keep]
    if rep.get("min_comm"): Z = Z[:, np.asarray(Z.sum(0)).ravel() >= rep["min_comm"]]
    U = sp.triu(A, 1).tocoo(); E = np.stack([U.row, U.col], 1).astype(np.int64); Z = (Z != 0).tocsr(); r = np.asarray(Z.sum(1)).ravel(); s = np.asarray(Z.sum(0)).ravel()
    f = dict(edges=E, N=A.shape[0], Z_indices=Z.indices, Z_indptr=Z.indptr, K=Z.shape[1])
    if X is not None: f |= dict(X_data=X.data, X_indices=X.indices, X_indptr=X.indptr, D=X.shape[1])
    np.savez_compressed(OUT / f"{name}.npz", **f)
    # re-read and check invariants on what was actually written
    q = np.load(OUT / f"{name}.npz"); E, N = q["edges"], int(q["N"]); assert (E[:, 0] < E[:, 1]).all() and E.min() >= 0 and E.max() < N
    assert len(np.unique(E[:, 0] * N + E[:, 1])) == len(E) and (np.bincount(E.ravel(), minlength=N) > 0).all()
    rep |= dict(nodes=N, edges=len(E), attributes=int(q["D"]) if "D" in q else 0, communities=int(q["K"]), isolated_removed=int((~keep).sum()), avg_degree=round(2 * len(E) / N, 2),
                components=int(connected_components(A, directed=False)[0]), unlabelled_nodes=int((r == 0).sum()), overlapping_nodes=int((r > 1).sum()), overlap_share=round(float((r > 1).mean()), 3),
                max_memberships=int(r.max()), community_size_min_median_max=[int(s.min()), float(np.median(s)), int(s.max())], sha256=hashlib.sha256((OUT / f"{name}.npz").read_bytes()).hexdigest())
    return name, rep

def nocd(name):
    z = np.load(RAW / "nocd" / f"{name}.npz", allow_pickle=False); A, asym, loops = canon(csr(z, "adj_matrix")); Z = csr(z, "labels")
    n, rep = finish(name, A, Z, csr(z, "attr_matrix"), dict(source="NOCD repository", raw_nodes=A.shape[0], asymmetric_entries=asym, self_loops=loops, label_values=sorted(map(float, np.unique(Z.data)))))
    p = PAPER[name]; rep["paper_nodes_edges_attr_comm"] = p
    rep["matches_paper"] = all(abs(a - b) <= max(.02 * b, 1) for a, b in zip((rep["nodes"], rep["edges"], rep["attributes"], rep["communities"]), p)); return n, rep

def snap(name):
    with gzip.open(RAW / "snap" / f"com-{name}.ungraph.txt.gz", "rt") as f: E = np.array([l.split() for l in f if l[0] != "#"], np.int64)
    with gzip.open(RAW / "snap" / f"com-{name}.top5000.cmty.txt.gz", "rt") as f: C = [np.array(l.split(), np.int64) for l in f]
    ids = np.unique(E); full = (len(ids), len(E)); dup = len(C) - len({tuple(sorted(c)) for c in C}); C = [np.array(c) for c in sorted({tuple(sorted(c)) for c in C})]
    use = np.unique(np.concatenate(C)); m = np.isin(E[:, 0], use) & np.isin(E[:, 1], use); E = np.searchsorted(use, E[m]); n = len(use)
    A, asym, loops = canon(sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)).tocsr()); r = np.concatenate([np.searchsorted(use, c) for c in C]); k = np.repeat(np.arange(len(C)), [len(c) for c in C])
    return finish(f"{name}_top5000", A, sp.coo_matrix((np.ones(len(r)), (r, k)), (n, len(C))), None, dict(source="SNAP", raw_nodes=full[0], raw_edges=full[1], matches_source_page=full == SNAP[name], duplicate_communities_removed=dup, self_loops=loops, min_comm=3))

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        fs = [ex.submit(nocd, n) for n in PAPER] + [ex.submit(snap, n) for n in SNAP]; rep = dict(f.result() for f in fs)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    for n, r in rep.items(): print(n, {k: v for k, v in r.items() if k not in ("sha256", "source")})
