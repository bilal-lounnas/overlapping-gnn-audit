"""Main benchmark runner. Usage: python run_main.py <overlap|disjoint> <ds1,ds2> <m1,m2> <nseeds> [out.jsonl]
Every (dataset, method, seed) result is appended as one JSON line; finished combos are skipped (resumable)."""
import sys, os, json, time, traceback, numpy as np, warnings
warnings.filterwarnings('ignore')
import resource
from ocd.data import load
from ocd import models as M, baselines as B
from ocd.metrics import overlap_scores, disjoint_scores

mode, dsets, methods, nseeds = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(','), int(sys.argv[4])
outp = sys.argv[5] if len(sys.argv) > 5 else f'results/{mode}.jsonl'
os.makedirs('results', exist_ok=True)
os.makedirs('runs', exist_ok=True)
done = set()
if os.path.exists(outp):
    for l in open(outp):
        r = json.loads(l)
        done.add((r['d'], r['m'], r['seed']))

GNN = {  # name -> train kwargs (all hyper-parameters fixed across datasets, NOCD defaults)
    'NOCD-X': dict(encoder='gcn', inputs='x'),
    'NOCD-G': dict(encoder='gcn', inputs='a'),
    'NOCD-XG': dict(encoder='gcn', inputs='xa'),
    'AGF-OCD': dict(encoder='gated', inputs='x|s'),
    # ablations
    'abl-S-only': dict(encoder='gcn', inputs='s'),
    'abl-concat': dict(encoder='gcn', inputs='xs'),
    'abl-mod': dict(encoder='gated', inputs='x|s', lam_mod=0.5),
    'abl-mean': dict(encoder='gated', inputs='x|s', fusion='mean'),
    'abl-scalar': dict(encoder='gated', inputs='x|s', fusion='scalar'),
    'AOCD': dict(encoder='attn', inputs='x'),  # NOCD with GAT encoder (Sismanis et al., FGCS 2025), re-implemented
}


def run(method, g, seed):
    A, X, Z = g['A'], g['X'], g['Z']
    K = Z.shape[1]
    t0 = time.time()
    F = None
    if method in GNN:
        o = M.train(g, seed=seed, **GNN[method])
        F = o['F']
        Zp = M.decode_threshold(F, 0.5)
        extra = dict(epochs=o['epochs'], n_params=o['n_params'], t_prep=o['t_prep'])
        if method == 'AGF-OCD':
            net = o['net']
            extra['gate_mean'] = float(net.last_gate.mean())
            Zg, _ = M.decode_gmm(F)
            extra['onmi_gmm'] = None if not g['overlapping'] else overlap_scores(Z, Zg, A)['onmi']
    elif method == 'BigCLAM':
        Zp, F = B.bigclam(A, K, seed)
        extra = {}
    elif method == 'Louvain':
        Zp = B.louvain(A, seed); extra = {}
    elif method == 'Leiden':
        Zp = B.leiden(A, seed); extra = {}
    elif method == 'LPA':
        Zp = B.label_prop(A, seed); extra = {}
    elif method == 'SC-GMM':
        Zp = B.spectral_gmm_overlap(A, K, seed); extra = {}
    elif method == 'Spectral':
        Zp = B.spectral_kmeans(A, K, seed); extra = {}
    elif method == 'KMeans-X':
        Zp = B.kmeans_features(X, K, seed); extra = {}
    elif method == 'SGC-KMeans':
        Zp = B.sgc_kmeans(A, X, K, seed=seed); extra = {}
    elif method == 'DMoN':
        Zp, F = B.dmon(A, X, K, seed); extra = {}
    else:
        raise ValueError(method)
    t = time.time() - t0
    if g['overlapping']:
        sc = overlap_scores(Z, Zp, A)
    else:
        if F is not None and method not in ('BigCLAM',):
            yp = F.argmax(1)
        elif F is not None:
            yp = F.argmax(1)
        else:
            yp = Zp.argmax(1)
        sc = disjoint_scores(g['y'], yp, A)
    if F is not None and method in ('AGF-OCD', 'NOCD-X', 'NOCD-G', 'NOCD-XG'):
        np.savez_compressed(f'runs/main__{g["name"]}__{method}__s{seed}.npz', F=F.astype(np.float32))
    return dict(t=t, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, **sc, **extra)


with open(outp, 'a') as out:
    for d in dsets:
        g = load(d)
        g['name'] = d
        for m in methods:
            for s in range(nseeds):
                if (d, m, s) in done:
                    continue
                try:
                    r = run(m, g, s)
                except Exception as e:
                    traceback.print_exc()
                    r = dict(error=str(e))
                out.write(json.dumps(dict(d=d, m=m, seed=s, **r)) + '\n')
                out.flush()
                key = 'onmi' if g['overlapping'] else 'nmi'
                print(f'{d:10s} {m:12s} s{s} {key}={r.get(key, float("nan")):.4f} t={r.get("t", 0):.1f}s', flush=True)
