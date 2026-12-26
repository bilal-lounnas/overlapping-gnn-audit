import pathlib, numpy as np, scipy.sparse as sp
P = pathlib.Path(__file__).resolve().parent / "processed"
def load(name):
    """edges, N, labels (boolean, empty communities removed), attributes."""
    z = np.load(P / f"{name}.npz"); N = int(z["N"]); T = np.zeros((N, int(z["K"])), bool); T[np.repeat(np.arange(N), np.diff(z["Z_indptr"])), z["Z_indices"]] = True
    X = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), (N, int(z["D"]))) if "D" in z else None
    return z["edges"], N, T[:, T.any(0)], X
