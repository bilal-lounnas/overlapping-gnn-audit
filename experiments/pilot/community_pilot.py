"""Follow-up pilot (SYNTHETIC): pool held-out edges over a whole community instead of
testing each membership. H0(k): held-out edges fall inside S_k in proportion to the
configuration-model weight of its pairs (pairs already in the fitting graph excluded)."""
import sys, json, itertools, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
from scipy.stats import binom
from null_pilot import graph, adj, nocd, bh, onmi, pr, N

def community_p(S, etr, ete):
    v = np.asarray(adj(etr).sum(1)).ravel() + 1e-9
    w = lambda s: ((v*s).sum()**2 - (v*v*s).sum())/2 - (v[etr[0]]*v[etr[1]]*s[etr[0]]*s[etr[1]]).sum()
    tot = w(np.ones(N)); out = []
    for k in range(S.shape[1]):
        s = S[:, k].astype(float)
        out.append(binom.sf((s[ete[0]]*s[ete[1]]).sum()-1, ete.shape[1], min(max(w(s)/tot, 0), 1)) if s.sum() > 2 else np.nan)
    return np.array(out)

def job(a):
    kind, deg, seed = a; torch.set_num_threads(1)
    rng = np.random.default_rng(1000*seed + deg + 17*len(kind)); e, Z = graph(kind, deg, rng)
    te = rng.random(e.shape[1]) < .2
    S = nocd(e[:, ~te], seed)[0] > .5
    p = community_p(S, e[:, ~te], e[:, te]); keep = bh(p, .1); R = S & keep
    r = dict(graph=kind, deg=deg, seed=seed, proposed=int(S.any(0).sum()), kept=int(keep.sum()), min_p=float(np.nanmin(p)))
    if kind == "planted": r["onmi_before"], r["onmi_after"] = onmi(S, Z), onmi(R, Z); r["prec"], r["rec"] = pr(R, Z)
    return r

if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(5) as ex: rows = list(ex.map(job, itertools.product(("er", "cm", "planted"), (10,), range(5))))
    json.dump(rows, open("results/pilot/community_pilot.json", "w"), indent=1)
    for r in rows: print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print("wall", round(time.time()-t))
