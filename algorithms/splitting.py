import numpy as np
def split_edges(E, eps, rng):
    h = rng.random(len(E)) < eps
    return E[~h], E[h]          # fitting graph B, hidden graph C
