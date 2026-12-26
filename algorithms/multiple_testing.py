import numpy as np
def harmonic(K): return float((1 / np.arange(1, K + 1)).sum())
def chains_needed(K, alpha): return int(np.ceil(K * harmonic(K) / alpha)) - 1
def step_up(p, alpha, dependence="any"):
    """Benjamini-Yekutieli ('any') or Benjamini-Hochberg ('prds')."""
    p = np.asarray(p, float); m = len(p)
    if m == 0: return np.zeros(0, bool)
    c = harmonic(m) if dependence == "any" else 1.0
    o = np.sort(p); ok = np.where(o <= alpha * np.arange(1, m + 1) / (m * c) * (1 + 1e-12))[0]
    return p <= o[ok[-1]] if len(ok) else np.zeros(m, bool)
