"""Less conservative reference rates: phi from fitting edges (B) or from a separate third of the hidden
edges (H), with or without dividing by the node's number of candidate memberships."""
import sys, glob, re, json; sys.path[:0] = ["experiments/pilot", "experiments/derivation_checks"]
import numpy as np
from null_pilot import adj, onmi
src = open("experiments/derivation_checks/membership_checks.py").read().split("rows = []")[0]; exec(src)
out = []
for f in sorted(glob.glob("results/derivation_checks/fit_*.npz")):
    deg, seed = map(int, re.findall(r"fit_(\d+)_(\d+)", f)[0]); z = np.load(f); rng = np.random.default_rng(seed)
    e, Z, te, F1 = z["e"], z["Z"], z["te"], z["F1"]; ce = e[:, te]; h = rng.random(ce.shape[1]) < 1/3
    B, H, C = adj(e[:, ~te]), adj(ce[:, h]), adj(ce[:, ~h]); S = F1 > .5; s = S.astype(float); X = truth(S, Z); Q = rank(F1, S)
    d = np.asarray(B.sum(1)).ravel(); share = ((d@s)[None]-d[:, None]*s-B@(d[:, None]*s))/(d.sum()-d-B@d)[:, None]
    core = Q <= .25; r = np.maximum(S.sum(1), 1)[:, None]; nC = EPS*2/3/(1-EPS)*d[:, None]; T = C@s
    for name, E_, nE in (("B", B, d), ("H", H, EPS/3/(1-EPS)*d)):
        TE = E_@s
        for split in (0, 1):
            den = np.array([(nE/(r[:, 0] if split else 1))[core[:, k]].sum() for k in range(S.shape[1])])
            phi = np.array([TE[core[:, k], k].sum() for k in range(S.shape[1])])/np.maximum(den, 1e-9)
            dl = np.maximum(nC*(phi[None]/(r if split else 1)-share), 1e-9)
            for c in GRID:
                G = Q <= c+1e-9
                out.append(dict(deg=deg, seed=seed, ref=name, split=split, cut=round(float(c), 1), est=float(1-((T-nC*share)*G).sum()/(dl*G).sum()),
                                wtrue=float((dl*(G&~X)).sum()/(dl*G).sum()), true=float((G&~X).sum()/G.sum()), onmi=onmi(G, Z)))
json.dump(out, open("results/derivation_checks/membership_variants.json", "w"))
for deg in (10, 30):
    for n in "BH":
        for sp_ in (0, 1):
            q = [x for x in out if (x["deg"], x["ref"], x["split"]) == (deg, n, sp_)]
            line = " ".join("cut%.1f est %.2f/true %.2f" % (c, np.mean([x["est"] for x in q if x["cut"] == c]), np.mean([x["wtrue"] for x in q if x["cut"] == c])) for c in (.3, .7, 1.))
            sel = []
            for a in (.1, .2):
                ch = [max([x for x in q if x["seed"] == sd and x["est"] <= a], key=lambda x: x["cut"], default=None) for sd in range(10)]; w = [x for x in ch if x]
                sel.append("a=%.1f picks %d/10 FDP %.2f ONMI %.2f exceed %d" % (a, len(w), np.mean([x["true"] for x in w]) if w else np.nan, np.mean([x["onmi"] for x in w]) if w else np.nan, sum(x["true"] > a for x in w)))
            print(deg, "ref", n, "split" if sp_ else "nosplit", "|", line, "|", " ; ".join(sel), "| sd(est) cut1 %.2f" % np.std([x["est"] for x in q if x["cut"] == 1.], ddof=1))
