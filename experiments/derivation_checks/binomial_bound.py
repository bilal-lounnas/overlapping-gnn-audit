"""Exact check of the Binomial bound with KNOWN odds: T|M is computed by convolution."""
import numpy as np
from scipy.stats import binom
rng = np.random.default_rng(0)
def pb(p):
    f = np.array([1.])
    for x in p: f = np.convolve(f, [1-x, x])
    return f
bad_mean = bad_share = n = 0; worst = 0; r = []
for rep in range(300):
    nin, nout = rng.integers(5, 60), rng.integers(40, 250)
    o = (rng.pareto(1.5, nin+nout)+1)*10**rng.uniform(-3, -.3)
    a, b = pb(o[:nin]/(1+o[:nin])), pb(o[nin:]/(1+o[nin:]))
    M = max(2, int(round((o/(1+o)).sum())))
    t = np.arange(0, min(M, nin)+1); t = t[M-t <= nout]
    q = a[t]*b[M-t]; q /= q.sum(); mu = (t*q).sum(); sh = o[:nin].sum()/o.sum()
    for i, x in enumerate(t):
        if x >= mu+1:
            ex = q[i:].sum(); n += 1
            bad_mean += ex > binom.sf(x-1, M, mu/M)*(1+1e-9)+1e-13
            bs = binom.sf(x-1, M, sh); bad_share += ex > bs*(1+1e-9)+1e-13
    r.append(mu/M/sh)
print("tail points", n, "| violations using true conditional mean:", bad_mean, "| using odds share pi:", bad_share, "| E[T|M]/(M*pi) range", round(min(r), 3), round(max(r), 3))
