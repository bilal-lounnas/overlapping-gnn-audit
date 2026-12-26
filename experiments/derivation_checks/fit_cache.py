"""Cache NOCD-G strengths on planted graphs: F1 from the fitting edges, F0 from all edges."""
import sys, itertools; sys.path.insert(0, "experiments/pilot")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch
from null_pilot import graph, nocd
def job(a):
    deg, seed = a; torch.set_num_threads(1)
    rng = np.random.default_rng(77000 + 1000*seed + deg); e, Z = graph("planted", deg, rng)
    te = rng.random(e.shape[1]) < .2
    np.savez_compressed(f"results/derivation_checks/fit_{deg}_{seed}.npz", e=e, Z=Z, te=te,
                        F1=nocd(e[:, ~te], seed)[0], F0=nocd(e, seed)[0])
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: list(ex.map(job, itertools.product((10, 30), range(10))))
