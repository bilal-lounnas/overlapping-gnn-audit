"""True K = 10, model given K_max = 20. Does the test recover the number of communities?"""
import sys, json, itertools, time; sys.path[:0] = ["experiments/pilot", "experiments/derivation_checks"]
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch, null_pilot as P
from swap_fast import pvals, by
def merge(S, tau):
    S = S[:, S.sum(0) >= 3]
    while S.shape[1] > 1:
        s = S.astype(float); I = s.T@s; n = s.sum(0); J = I/(n[:, None]+n[None]-I); np.fill_diagonal(J, 0)
        if J.max() < tau: break
        i, j = np.unravel_index(J.argmax(), J.shape); S[:, i] |= S[:, j]; S = np.delete(S, j, 1)
    return S
def merge_lift(S, e, tau=.5):
    """Fitting edges only. Merge i,j if the edge lift BETWEEN their exclusive parts is at least tau times
    the smaller lift inside them: fragments of one community pass, distinct communities should not."""
    d = np.bincount(e.ravel(), minlength=len(S)).astype(float); m2 = d.sum(); A = P.adj(e)
    while S.shape[1] > 1:
        K = S.shape[1]; best = (tau, None)
        ins = []
        for k in range(K):
            s = S[:, k].astype(float); ins.append((s@(A@s))*m2/max((d@s)**2-(d*d)@s, 1e-9))
        for i in range(K):
            for j in range(i):
                x, y = (S[:, i]&~S[:, j]).astype(float), (S[:, j]&~S[:, i]).astype(float)
                if min(x.sum(), y.sum()) < 3: r = 9.
                else: r = (x@(A@y))*m2/max((d@x)*(d@y), 1e-9)/max(min(ins[i], ins[j]), 1e-9)
                if r >= best[0]: best = (r, (i, j))
        if best[1] is None: break
        i, j = best[1]; S = S.copy(); S[:, i] |= S[:, j]; S = np.delete(S, j, 1)
    return S
def job(a):
    kind, deg, seed = a; torch.set_num_threads(1); rng = np.random.default_rng([9, seed, deg, len(kind)])
    P.K = 10; e, Z = P.graph(kind, deg, rng); te = rng.random(e.shape[1]) < .2
    P.K = 20; F = P.nocd(e[:, ~te], seed)[0] > .5; P.K = 10
    out = dict(kind=kind, deg=deg, seed=seed, true_K=int(Z.any(0).sum())); out["test_sec"] = out["steps"] = 0
    f = lambda X: P.onmi(X, Z) if kind == "planted" else None
    S1 = merge(F, .5)
    for name, S in (("jac", S1), ("lift", merge_lift(S1, e[:, ~te]))):
        K = S.shape[1]; R = int(np.ceil(K*(1/np.arange(1, K+1)).sum()/.1)); t = time.time()
        p1 = np.array([pvals(e[:, te], e[:, ~te], S, [j for j in range(K) if j != k], R, seed)[k] for k in range(K)])
        out["test_sec"] += time.time()-t; out["steps"] += K*(R+1)*4*int(te.sum()); X = S[:, by(p1, .1)]
        out.update({name+"_cand": K, name+"_kept": X.shape[1], name+"_onmi_before": f(S), name+"_onmi_after": f(X)})
    return out
if __name__ == "__main__":
    J = [(k, d, s) for k, d in (("planted", 10), ("planted", 30), ("cm", 10)) for s in range(5)]
    with ProcessPoolExecutor(5) as ex: r = list(ex.map(job, J))
    json.dump(r, open("results/derivation_checks/adaptive_k.json", "w"), indent=1)
    for x in r: print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in x.items() if v is not None and k not in ("steps", "test_sec")))
    print("swap proposals per second (1 core): %.2g" % (sum(x["steps"] for x in r)/sum(x["test_sec"] for x in r)))
