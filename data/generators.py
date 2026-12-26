"""Synthetic graphs for calibration. All are SYNTHETIC; none is used as real data."""
import numpy as np
from algorithms.swap_test import neighbour_lists, _walk

def degree_parameters(N, kind, rng):
    return np.ones(N) if kind == "er" else np.minimum(rng.pareto(1.5, N) + 1, 25)

def logit_graph(N, deg, theta, S, eta, rng):
    """Independent edges, odds = c * theta_u * theta_v * exp(sum_j eta_j 1{u,v in S_j}); c fixes the mean degree."""
    u, v = np.triu_indices(N, 1); lw = np.log(theta[u]) + np.log(theta[v])
    for j in range(S.shape[1]):
        if eta[j]: lw += eta[j] * (S[u, j] & S[v, j])
    lo, hi = -25., 10.
    for _ in range(45):
        c = (lo + hi) / 2; lo, hi = (c, hi) if (1 / (1 + np.exp(-(c + lw)))).sum() < deg * N / 2 else (lo, c)
    e = rng.random(len(u)) < 1 / (1 + np.exp(-(c + lw))); return np.stack([u[e], v[e]], 1).astype(np.int64)

def sparse_config(N, deg, theta, rng):
    """Large N, no communities. Same law as logit_graph with odds lam_uv = c theta_u theta_v, sampled exactly:
    draw Poisson(lam) pairs, keep distinct ones (prob 1-exp(-lam)), thin by lam/(1+lam) / (1-exp(-lam)) <= 1."""
    m = rng.poisson(deg * N / 2); p = theta / theta.sum(); E = np.sort(rng.choice(N, (m, 2), p=p), 1); E = np.unique(E[E[:, 0] < E[:, 1]], axis=0).astype(np.int64)
    lam = deg * N * p[E[:, 0]] * p[E[:, 1]]; return E[rng.random(len(E)) < lam / (1 + lam) / -np.expm1(-lam)]

def close_triangles(E, N, share, rng):
    """Remove a share of edges at random, then add as many by closing random open wedges: violates edge independence."""
    k = int(share * len(E)); E = E[rng.permutation(len(E))[k:]]; adj = [set() for _ in range(N)]
    for a, b in E.tolist(): adj[a].add(b); adj[b].add(a)
    new, tries = [], 0
    while len(new) < k and tries < 100 * k + 100:
        tries += 1; w = int(rng.integers(N))
        if len(adj[w]) < 2: continue
        a, b = rng.choice(sorted(adj[w]), 2, replace=False).tolist()
        if b not in adj[a]: adj[a].add(b); adj[b].add(a); new.append((min(a, b), max(a, b)))
    return np.concatenate([E, np.array(new, np.int64).reshape(-1, 2)])

def randomise_degrees_fixed(E, N, rng, mult=20):
    """Degree-preserving randomisation of a whole graph by double-edge swaps."""
    X = E.copy(); ptr, nbr = neighbour_lists(X, N); none = np.zeros(N + 1, np.int64); z = np.zeros((N, 1), np.uint64)
    X = X[rng.permutation(len(X))]; _seed(int(rng.integers(2**31))); _walk(X, ptr, nbr, none, np.zeros(1, np.int64), z, np.zeros(1, np.uint64), mult * len(X)); return np.sort(X, 1)

import numba as nb
@nb.njit
def _seed(s): np.random.seed(s)
