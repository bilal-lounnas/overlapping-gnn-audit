"""Simulation checks of the null distributions (SYNTHETIC; no GNN).
A: graphs with no communities (beta-model). Candidates chosen by looking at the fitting edges.
B: S1 is a real community, S2 shares 60% of it but has no excess of its own."""
import sys, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, networkx as nx
from scipy.stats import binom, hypergeom
N, EPS, R = 400, .2, 199

def sample(th, rng, bump=None):
    """Independent edges with odds theta_u*theta_v (times exp(eta) inside bump)."""
    iu = np.triu_indices(N, 1); o = th[iu[0]]*th[iu[1]]
    if bump is not None: o = o*np.where(bump[iu[0]] & bump[iu[1]], np.exp(2.5), 1)
    e = rng.random(o.size) < o/(1+o)
    return np.stack([iu[0][e], iu[1][e]])

def walk(C, B, steps, rng, keep=None):
    """Double-edge swaps: preserve degrees, avoid fitting edges, loops, multi-edges and
    (if keep is given) preserve the number of edges inside `keep`. Rejected = stay put."""
    C = C.copy(); m = len(C); s = {a*N+b for a, b in C}
    I = rng.integers(m, size=(steps, 2)).tolist(); X = (rng.random(steps) < .5).tolist()
    C = C.tolist()
    for (i, j), x in zip(I, X):
        if i == j: continue
        a, b = C[i]; c, d = C[j]
        if x: c, d = d, c
        if a == d or c == b: continue
        p = (a, d) if a < d else (d, a); q = (c, b) if c < b else (b, c)
        kp, kq = p[0]*N+p[1], q[0]*N+q[1]
        if kp == kq or kp in s or kq in s or kp in B or kq in B: continue
        if keep is not None and (keep[a]&keep[b])+(keep[c]&keep[d]) != (keep[a]&keep[d])+(keep[c]&keep[b]): continue
        s -= {C[i][0]*N+C[i][1], C[j][0]*N+C[j][1]}; s |= {kp, kq}
        C[i], C[j] = list(p), list(q)
    return np.array(C)

def swap_p(C, B, S, rng, keep=None, mult=4):
    """Besag-Clifford parallel method: valid for any chain length."""
    T = lambda C: (S[C[:, 0]] & S[C[:, 1]]).sum(0)
    L = mult*len(C); t = T(C); hub = walk(C, B, L, rng, keep)
    return (1+sum((T(walk(hub, B, L, rng, keep)) >= t).astype(int) for _ in range(R)))/(R+1)

def analytic(S, fit, test, v):
    """(binomial with degree weights, hypergeometric)"""
    a, b = [], []
    for s in S.T:
        f = s.astype(float); inB = (s[fit[0]] & s[fit[1]])
        w = lambda f: ((v*f).sum()**2-(v*v*f).sum())/2 - (v[fit[0]]*v[fit[1]]*f[fit[0]]*f[fit[1]]).sum()
        t = (s[test[0]] & s[test[1]]).sum(); n = s.sum()
        a.append(binom.sf(t-1, test.shape[1], np.clip(w(f)/w(np.ones(N)), 0, 1)))
        b.append(hypergeom.sf(t-1, N*(N-1)//2-fit.shape[1], n*(n-1)//2-inB.sum(), test.shape[1]))
    return np.array(a), np.array(b)

def job(a):
    kind, seed = a; rng = np.random.default_rng(seed + (10**6 if kind == "heavy" else 2*10**6 if kind == "overlap" else 0))
    th = np.ones(N) if kind == "homog" else np.minimum(rng.pareto(1.5, N)+1, 25)
    tgt = 10.; lo, hi = 1e-4, 10.
    iu = np.triu_indices(N, 1); w = th[iu[0]]*th[iu[1]]
    for _ in range(40):
        c = (lo*hi)**.5; lo, hi = (c, hi) if (c*w/(1+c*w)).sum() < tgt*N/2 else (lo, c)
    th = th*c**.5
    S1 = np.zeros(N, bool); S1[rng.permutation(N)[:80]] = True
    e = sample(th, rng, S1 if kind == "overlap" else None)
    te = rng.random(e.shape[1]) < EPS; fit, test = e[:, ~te], e[:, te]
    v = np.bincount(fit.ravel(), minlength=N).astype(float); B = {a*N+b for a, b in fit.T.tolist()}
    if kind == "overlap":
        S2 = np.zeros(N, bool); S2[rng.choice(np.where(S1)[0], 48, False)] = True; S2[rng.choice(np.where(~S1)[0], 32, False)] = True
        S = S2[:, None]
        return dict(kind=kind, binom=analytic(S, fit, test, v)[0].tolist(), swap=swap_p(test.T, B, S, rng).tolist(),
                    swap_cond=swap_p(test.T, B, S, rng, S1).tolist(), swap_S1=swap_p(test.T, B, S1[:, None], rng).tolist())
    G = nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from(fit.T.tolist())
    cs = [c for c in nx.community.louvain_communities(G, seed=seed) if len(c) >= 8]
    o = np.argsort(v + 1e-6*rng.random(N))
    S = np.zeros((N, len(cs)+2), bool)
    for k, c in enumerate(cs): S[list(c), k] = True
    S[o[:160], -2] = True; S[o[-40:], -1] = True          # low-degree set, hub set
    b, h = analytic(S, fit, test, v)
    ve = np.bincount(e.ravel(), minlength=N).astype(float)
    nb = analytic(S, e[:, :0], e, ve)[0]
    return dict(kind=kind, nc=len(cs), binom=b.tolist(), hyper=h.tolist(), naive=nb.tolist(), swap=swap_p(test.T, B, S, rng).tolist())

if __name__ == "__main__":
    n = int(sys.argv[1]); t = time.time(); J = [(k, s) for k in ("homog", "heavy", "overlap") for s in range(n)]
    with ProcessPoolExecutor(4) as ex: rows = list(ex.map(job, J, chunksize=4))
    json.dump(rows, open("results/derivation_checks/null_checks.json", "w"))
    for kind in ("homog", "heavy"):
        q = [r for r in rows if r["kind"] == kind]
        for m in ("naive", "hyper", "binom", "swap"):
            lou = np.concatenate([r[m][:r["nc"]] for r in q]); low = np.array([r[m][-2] for r in q]); hub = np.array([r[m][-1] for r in q])
            print(kind, f"{m:6}", "P(p<=.05): louvain %.3f (n=%d) low-degree %.3f hubs %.3f" % ((lou <= .05).mean(), lou.size, (low <= .05).mean(), (hub <= .05).mean()),
                  "| P(p<=.1) louvain %.3f" % (lou <= .1).mean())
    q = [r for r in rows if r["kind"] == "overlap"]
    for m in ("binom", "swap", "swap_cond", "swap_S1"): print("overlap", m, "P(p<=.05) = %.3f" % np.mean([r[m][0] <= .05 for r in q]), "n=%d" % len(q))
    print("wall", round(time.time()-t))
