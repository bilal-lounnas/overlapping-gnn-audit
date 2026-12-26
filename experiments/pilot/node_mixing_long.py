"""PILOT (master 778001): does the rigid per-node walk free the edges in triangles when it is much longer? Mixing only."""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.pilot.node_mixing import one
if __name__ == "__main__":
    print("closure mult | moved(no tri) moved(in tri) share(in tri) return returned seconds/walk")
    with ProcessPoolExecutor(3) as p:
        for a, r in p.map(one, [(c, np.inf, 1, m) for m in (256, 4096, 32768) for c in (0., .25, .5)]): print(a[0], a[3], "|", *np.round(r, 4), flush=True)
