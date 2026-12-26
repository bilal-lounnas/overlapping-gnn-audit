"""Does the pooled estimate track the true share of false memberships? (SYNTHETIC, cached GNN fits)"""
import sys, glob, json, re; sys.path.insert(0, "experiments/pilot")
import numpy as np
from scipy.optimize import linear_sum_assignment
from null_pilot import adj, onmi, N
EPS, GRID = .2, np.arange(.3, 1.01, .1)
def truth(S, Z):
    i, j = linear_sum_assignment(-(S.T.astype(float)@Z)); X = np.zeros_like(S); X[:, i] = Z[:, j]; return X
def rank(F, S):
    Q = np.full(F.shape, np.inf)
    for k in range(F.shape[1]):
        c = np.where(S[:, k])[0]; Q[c[np.argsort(-F[c, k])], k] = np.arange(1, len(c)+1)/max(len(c), 1)
    return Q
rows = []
for f in sorted(glob.glob("results/derivation_checks/fit_*.npz")):
    deg, seed = map(int, re.findall(r"fit_(\d+)_(\d+)", f)[0]); z = np.load(f)
    e, Z, te, F1, F0 = z["e"], z["Z"], z["te"], z["F1"], z["F0"]
    B, C = adj(e[:, ~te]), adj(e[:, te]); S = F1 > .5; s = S.astype(float); X = truth(S, Z); Q = rank(F1, S)
    d = np.asarray(B.sum(1)).ravel(); nh = EPS/(1-EPS)*d
    share = ((d@s)[None] - d[:, None]*s - B@(d[:, None]*s))/(d.sum()-d-B@d)[:, None]
    core = Q <= .25; T = C@s; TB = B@s
    phi = np.array([TB[core[:, k], k].sum()/max(d[core[:, k]].sum(), 1) for k in range(S.shape[1])])
    mu0 = nh[:, None]*share; dl = np.maximum(nh[:, None]*(phi[None]-share), 1e-9)
    Cf = e[:, te]; L = np.log(2*len(GRID)/.1)
    cand = {}
    for c in GRID:
        G = Q <= c+1e-9; g = G.astype(float); D = (dl*g).sum()
        W = ((T-mu0)*g).sum()
        hw = (g[Cf[0]]*s[Cf[1]]+g[Cf[1]]*s[Cf[0]]).sum(1); b = max(hw.max(), 1)
        V = (b*np.sqrt(L/2)+np.sqrt((hw**2).sum()+b*b*L/2))**2
        U = 1-(W-np.sqrt(2*V*L)-b*L/3)/D
        r = dict(deg=deg, seed=seed, cut=round(float(c), 1), est=1-W/D, ucb=U, true=float((G&~X).sum()/G.sum()),
                 wtrue=float((dl*(G&~X)).sum()/D), plain=float(1-((T-mu0)/dl*g)[G & (nh[:, None] > 0)].sum()/G.sum()))
        rows.append(r); cand[c] = (r, G)
    Q0 = rank(F0, F0 > 0)
    S0 = F0 > .5
    for a in (.05, .1, .2):
        for m in ("est", "ucb"):
            ok = [c for c in GRID if cand[c][0][m] <= a]
            if not ok: rows.append(dict(sel=m, deg=deg, seed=seed, alpha=a, none=1)); continue
            c = max(ok); r, G = cand[c]
            # refit stand-in: same per-community sizes, strengths from the all-edges fit
            i, j = linear_sum_assignment(-(S.T.astype(float)@S0)); R = np.zeros_like(S)
            for k, l in zip(i, j):
                R[np.argsort(-F0[:, l])[:int(G[:, k].sum())], k] = True
            rows.append(dict(sel=m, deg=deg, seed=seed, alpha=a, none=0, cut=float(c), fdp=r["true"], onmi=onmi(G, Z), rec=float((G&X).sum()/Z.sum()),
                             onmi_refit=onmi(R, Z), fdp_refit=float((R&~truth(R, Z)).sum()/R.sum()), onmi_all=onmi(S, Z), onmi_full=onmi(S0, Z)))
json.dump(rows, open("results/derivation_checks/membership_checks.json", "w"))
A = [r for r in rows if "sel" not in r]
for deg in (10, 30):
    for c in (.3, .5, .7, .9, 1.):
        q = [r for r in A if r["deg"] == deg and r["cut"] == round(c, 1)]
        print(deg, "cut", c, {k: f"{np.mean([r[k] for r in q]):.3f}+-{np.std([r[k] for r in q], ddof=1):.3f}" for k in ("true", "wtrue", "est", "plain", "ucb")}, "ucb covers", np.mean([r["ucb"] >= r["wtrue"] for r in q]), "est>=true", np.mean([r["est"] >= r["wtrue"] for r in q]))
    for a in (.05, .1, .2):
        for m in ("est", "ucb"):
            q = [r for r in rows if r.get("sel") == m and r["deg"] == deg and r["alpha"] == a]; w = [r for r in q if not r["none"]]
            print(deg, "select", m, "alpha", a, "no cut in", len(q)-len(w), "of", len(q), {k: round(float(np.mean([r[k] for r in w])), 3) for k in ("cut", "fdp", "rec", "onmi", "onmi_refit", "fdp_refit", "onmi_all", "onmi_full")} if w else "", "FDP>alpha in", sum(r["fdp"] > a for r in w))
