"""EXPLORATORY, added after calibration results: transitivity of real graphs, their randomised copies and the stress graphs."""
import pathlib, sys, numpy as np, scipy.sparse as sp
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from data import generators as g
def tr(E, N):
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (N, N)).tocsr(); A = A + A.T; d = np.asarray(A.sum(1)).ravel(); return (A @ A).multiply(A).sum() / (d * (d - 1)).sum()
r = np.random.default_rng(777); rows = []
for f in (0, .1, .25, .5):
    v = []
    for _ in range(20):
        E = g.logit_graph(500, 10, g.degree_parameters(500, "cm", r), np.zeros((500, 0), bool), [], r); v.append(tr(g.close_triangles(E, 500, f, r) if f else E, 500))
    rows.append((f"stress closure {f}", np.mean(v), ""))
for n in "fb_348 fb_414 fb_686 fb_698 fb_1684 fb_1912 mag_cs mag_eng mag_chem mag_med dblp_top5000 amazon_top5000".split():
    z = np.load(ROOT / f"data/processed/{n}.npz"); E, N = z["edges"], int(z["N"]); rows.append((n, tr(E, N), round(float(tr(g.randomise_degrees_fixed(E, N, r), N)), 3)))
print("graph,transitivity,transitivity_after_degree_preserving_randomisation"); [print(a, round(float(b), 3), c, sep=",") for a, b, c in rows]
