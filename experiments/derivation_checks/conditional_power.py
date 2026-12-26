"""Conditional test of S2 given a real overlapping community S1 (24 of 80 nodes shared)."""
import sys, json; sys.path.insert(0, "experiments/derivation_checks")
from concurrent.futures import ProcessPoolExecutor
import numpy as np; from swap_fast import pvals
N = 400
def job(a):
    eta, deg, seed = a; rng = np.random.default_rng([5, seed, int(eta*10), deg])
    th = np.minimum(rng.pareto(2.5, N)+1, 10); iu = np.triu_indices(N, 1); pm = rng.permutation(N)
    S = np.zeros((N, 2), bool); S[pm[:80], 0] = True; S[pm[56:136], 1] = True
    w = th[iu[0]]*th[iu[1]]*np.exp(2.*(S[iu[0], 0]&S[iu[1], 0])+eta*(S[iu[0], 1]&S[iu[1], 1])); lo, hi = 1e-6, 10.
    for _ in range(40):
        c = (lo*hi)**.5; lo, hi = (c, hi) if (c*w/(1+c*w)).sum() < deg*N/2 else (lo, c)
    x = rng.random(w.size) < c*w/(1+c*w); e = np.stack([iu[0][x], iu[1][x]]); te = rng.random(e.shape[1]) < .2
    f = lambda k: float(pvals(e[:, te], e[:, ~te], S, k, 199, seed)[1])
    return eta, deg, f([0]), f([])
if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex: r = np.array(list(ex.map(job, [(h, d, s) for h in (0., 1., 2.) for d in (10, 30) for s in range(400)], chunksize=20)))
    np.savetxt("results/derivation_checks/conditional_power.csv", r, delimiter=",", header="eta2,deg,p_conditional,p_degree_only", comments="")
    for h in (0., 1., 2.):
        for d in (10, 30):
            q = r[(r[:, 0] == h) & (r[:, 1] == d)]
            print("eta2", h, "deg", d, "P(p<=.05): conditional %.3f degree-only %.3f" % tuple((q[:, 2:] <= .05).mean(0)), "| conditional P(p<=.1) %.3f P(p<=.5) %.3f" % ((q[:, 2] <= .1).mean(), (q[:, 2] <= .5).mean()))
