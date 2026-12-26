import numpy as np
import scipy.sparse as sp
import os

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data')

OVERLAP = ['fb_0', 'fb_107', 'fb_1684', 'fb_1912', 'fb_3437', 'fb_348', 'fb_414', 'fb_686', 'fb_698',
           'mag_eng', 'mag_cs', 'mag_chem', 'mag_med']
DISJOINT = ['Cora', 'CiteSeer', 'PubMed', 'amazon_electronics_photo', 'amazon_electronics_computers', 'ms_academic_cs']
PRETTY = {'fb_0': 'Facebook-0', 'fb_107': 'Facebook-107', 'fb_1684': 'Facebook-1684', 'fb_1912': 'Facebook-1912',
          'fb_3437': 'Facebook-3437', 'fb_348': 'Facebook-348', 'fb_414': 'Facebook-414', 'fb_686': 'Facebook-686',
          'fb_698': 'Facebook-698', 'mag_eng': 'MAG-Eng', 'mag_cs': 'MAG-CS', 'mag_chem': 'MAG-Chem', 'mag_med': 'MAG-Med',
          'Cora': 'Cora', 'CiteSeer': 'CiteSeer', 'PubMed': 'PubMed', 'amazon_electronics_photo': 'Amazon-Photo',
          'amazon_electronics_computers': 'Amazon-Computers', 'ms_academic_cs': 'Coauthor-CS'}


def _csr(loader, key, sep='.'):
    return sp.csr_matrix((loader[key + sep + 'data'], loader[key + sep + 'indices'], loader[key + sep + 'indptr']),
                         shape=loader[key + sep + 'shape'])


def _clean_adj(A):
    A = A.tocsr().astype(np.float32)
    A = A.maximum(A.T)
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def load(name):
    """Return dict with A (csr, symmetric, binary), X (csr), Z (N x K binary float32 ground truth)."""
    if name in OVERLAP:
        z = dict(np.load(os.path.join(ROOT, 'nocd', name + '.npz'), allow_pickle=True))
        A = _clean_adj(_csr(z, 'adj_matrix'))
        X = _csr(z, 'attr_matrix').astype(np.float32)
        Z = _csr(z, 'labels').toarray().astype(np.float32)
        return dict(A=A, X=X, Z=Z, overlapping=True)
    if name in ['Cora', 'CiteSeer', 'PubMed']:
        from torch_geometric.datasets import Planetoid
        d = Planetoid(os.path.join(ROOT, 'planetoid'), name)[0]
        N = d.num_nodes
        ei = d.edge_index.numpy()
        A = _clean_adj(sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(N, N)))
        X = sp.csr_matrix(d.x.numpy())
        y = d.y.numpy()
    else:
        z = dict(np.load(os.path.join(ROOT, 'gnnb', name + '.npz'), allow_pickle=True))
        A = _clean_adj(_csr(z, 'adj', '_'))
        X = _csr(z, 'attr', '_').astype(np.float32)
        y = z['labels']
        # largest connected component, as is standard (Shchur et al., 2018)
        nc, comp = sp.csgraph.connected_components(A)
        keep = comp == np.bincount(comp).argmax()
        A, X, y = A[keep][:, keep], X[keep], y[keep]
    K = int(y.max()) + 1
    Z = np.zeros((A.shape[0], K), dtype=np.float32)
    Z[np.arange(len(y)), y] = 1
    return dict(A=A.tocsr(), X=X.tocsr(), Z=Z, overlapping=False, y=y)


def stats(name):
    g = load(name)
    A, X, Z = g['A'], g['X'], g['Z']
    N = A.shape[0]
    return dict(name=PRETTY[name], N=N, E=int(A.nnz // 2), D=X.shape[1], K=Z.shape[1],
                avg_deg=A.nnz / N, overlap=float((Z.sum(1)).mean()),
                frac_overlap=float((Z.sum(1) > 1).mean()), unassigned=float((Z.sum(1) == 0).mean()))
