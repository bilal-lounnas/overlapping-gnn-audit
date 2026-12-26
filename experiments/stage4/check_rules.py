"""Checks of the rival rules before the protocol is frozen. Usage: python experiments/stage4/check_rules.py"""
import pathlib, sys; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np, scipy.sparse as sp, networkx as nx
from experiments.stage4.rules import focs, config_tail
from concurrent.futures import ProcessPoolExecutor

def one(r):
    """The paper's null experiment: 100 nodes, power-law degrees (exponent 2) on 10..50, Louvain, one random community."""
    from data.generators import randomise_degrees_fixed
    rng = np.random.default_rng([4, r]); v = np.arange(10, 51); w = v ** -2.; d = rng.choice(v, 100, p=w / w.sum()); d[0] += d.sum() % 2
    if not nx.is_graphical(d.tolist()): return None
    E = randomise_degrees_fixed(np.array(nx.havel_hakimi_graph(d.tolist()).edges(), np.int64), 100, rng); g = nx.Graph(); g.add_nodes_from(range(100)); g.add_edges_from(E.tolist())
    C = [c for c in nx.community.louvain_communities(g, seed=r) if len(c) > 2]; s = np.zeros(100, bool); s[list(C[rng.integers(len(C))])] = True
    A = sp.csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (100, 100)); A = A + A.T; return [focs(A, s, rng, outside=True), focs(A, s, rng, outside=False), config_tail(E, s)]

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: P = np.array([x for x in ex.map(one, range(1000), chunksize=20) if x])
    print("null graphs", len(P)); [print(f"{n:32s}", {a: round(float((P[:, i] <= a).mean()), 3) for a in (.01, .05, .1, .25, .5, .75)}) for i, n in enumerate(["FOCS, member moved out", "FOCS, member left in", "configuration tail (He et al.)"])]
    rng = np.random.default_rng(0); d = rng.integers(1, 7, 30); d[0] += d.sum() % 2; stubs = np.repeat(np.arange(30), d); s = np.arange(30) < 10; X = []
    for _ in range(40000): e = rng.permutation(stubs).reshape(-1, 2); X.append((s[e[:, 0]] & s[e[:, 1]]).sum())
    X = np.array(X)
    for k in range(0, X.max() + 1, 2):
        e = None
        for _ in range(20000):
            t = rng.permutation(stubs).reshape(-1, 2)
            if (s[t[:, 0]] & s[t[:, 1]]).sum() == k: e = t; break
        if e is not None: print("tail at", k, "exact", round(config_tail(e, s), 4), "simulated", round(float((X >= k).mean()), 4))
