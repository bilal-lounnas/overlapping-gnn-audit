"""Label-free hyper-parameter tuning + final multi-seed runs for ALL methods.

Protocol (identical for every method):
  1. For each dataset, every configuration in the method's grid is run with seed 0.
  2. The configuration with the highest overlapping modularity Q_ov (Shen et al., 2009) of the detected cover
     is selected. Ground-truth communities are NOT used for selection.
  3. The selected configuration is run with all seeds; these runs are reported.
A configuration = (training hyper-parameters, post-processing hyper-parameters). Post-processing parameters
(thresholds, Birch radius) are applied to the same trained model, so they cost no extra training.

Usage: python run_tuned.py <dataset> <method1,method2,...> <nseeds>
Results: results/tune.jsonl (all grid points, seed 0) and results/final.jsonl (selected config, all seeds)."""
import sys, os, json, time, itertools, numpy as np, warnings
warnings.filterwarnings('ignore')
import torch
from ocd.data import load
from ocd import models as M, baselines as B, recent as R
from ocd.metrics import overlap_scores, modularity_overlap

torch.set_num_threads(2)
os.makedirs('results', exist_ok=True)
os.makedirs('runs_t', exist_ok=True)

BERPO = {'NOCD-X': dict(encoder='gcn', inputs='x'), 'NOCD-G': dict(encoder='gcn', inputs='a'),
         'NOCD-XG': dict(encoder='gcn', inputs='xa'), 'AGF-OCD': dict(encoder='gated', inputs='x|s'),
         'AOCD': dict(encoder='attn', inputs='x')}

# ------------------------------------------------------------------ grids: (training grid, post-processing grid)
def grids(m, g):
    K = g['Z'].shape[1]
    if m in BERPO:
        hs = [64, 128] if m == 'AOCD' else [64, 128, 256]
        return [dict(hid=h) for h in hs], [dict(rho=r) for r in [0.3, 0.5, 0.7]]
    if m == 'BigCLAM':
        return [dict(lr=v) for v in [0.01, 0.05, 0.1]], [dict(thr='delta'), dict(thr=0.5)]
    if m in ('Louvain', 'Leiden'):
        return [dict(res=v) for v in [0.5, 1.0, 2.0]], [dict()]
    if m == 'LPA':
        return [dict()], [dict()]
    if m == 'SC-GMM':
        return [dict()], [dict(tau=None), dict(tau=0.1), dict(tau=0.3)]
    if m == 'DMoN':
        return [dict(collapse=v) for v in [0.5, 1.0, 2.0]], [dict()]
    if m == 'UCoDe':
        return [dict(variant=v) for v in ['X', 'G']], [dict(thr=v) for v in [0.5, 0.7, 0.9]]
    if m == 'DGCluster':
        return [dict()], [dict(birch=v) for v in [0.3, 0.5, 0.7]] + [dict(birch=0.5, nk=K)]
    if m == 'DPCNCM':
        return [dict(order=o, tkl=tkl) for o in ['asc', 'desc'] for tkl in [(4, 4, 4), (7, 7, 7), (10, 10, 8)]], [dict()]
    raise ValueError(m)


def key(d):
    return '_'.join(f'{k}={v}' for k, v in sorted(d.items())).replace(' ', '').replace(',', '-').replace('(', '').replace(')', '') or 'default'


# ------------------------------------------------------------------ train: returns an artefact (array) to decode
def train(m, g, seed, tc):
    A, X, Z = g['A'], g['X'], g['Z']
    K = Z.shape[1]
    if m in BERPO:
        # re-use the earlier benchmark's trained outputs for the default width (identical code and seed)
        if tc['hid'] == 128 and m != 'AOCD':
            fn = f'runs/main__{g["name"]}__{m}__s{seed}.npz'
            if os.path.exists(fn):
                return np.load(fn)['F'], None
        o = M.train(g, seed=seed, hid=tc['hid'], **BERPO[m])
        return o['F'], o['t_train'] + o['t_prep']
    if m == 'BigCLAM':
        Zd, F = B.bigclam(A, K, seed, lr=tc['lr'])
        return F, None
    if m == 'Louvain':
        return B.louvain(A, seed, tc['res']), None
    if m == 'Leiden':
        return B.leiden(A, seed, tc['res']), None
    if m == 'LPA':
        return B.label_prop(A, seed), None
    if m == 'SC-GMM':
        return B.spectral_gmm_overlap(A, K, seed, return_P=True), None
    if m == 'DMoN':
        return B.dmon(A, X, K, seed, collapse=tc['collapse'])[1], None
    if m == 'UCoDe':
        return R.ucode(A, X, K, seed, variant=tc['variant']), None
    if m == 'DGCluster':
        return R.dgcluster(A, X, seed), None
    if m == 'DPCNCM':
        t, k, l = tc['tkl']
        return R.dpcncm(A, X, K, t, k, l, dc=0.2, order=tc['order']), None
    raise ValueError(m)


def decode(m, art, pc, g):
    A, K = g['A'], g['Z'].shape[1]
    if m in BERPO:
        return (art > pc['rho']).astype(np.float32)
    if m == 'BigCLAM':
        eps = A.nnz / (A.shape[0] ** 2 - A.shape[0])
        thr = np.sqrt(-np.log(1 - eps)) if pc['thr'] == 'delta' else pc['thr']
        return (art > thr).astype(np.float32)
    if m in ('Louvain', 'Leiden', 'LPA', 'DPCNCM'):
        return art
    if m == 'SC-GMM':
        return B.gmm_decode(art, K, pc['tau'])
    if m == 'DMoN':
        Zp = np.zeros_like(art, dtype=np.float32); Zp[np.arange(len(art)), art.argmax(1)] = 1
        return Zp
    if m == 'UCoDe':
        return (art > pc['thr']).astype(np.float32)
    if m == 'DGCluster':
        return R.birch_clusters(art, pc['birch'], pc.get('nk'))
    raise ValueError(m)


def load_jsonl(fn):
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


def run(dname, methods, nseeds):
    g = load(dname); g['name'] = dname
    tune_done = {(r['d'], r['m'], r['tc'], r['pc']) for r in load_jsonl('results/tune.jsonl')}
    final_done = {(r['d'], r['m'], r['seed']) for r in load_jsonl('results/final.jsonl')}
    for m in methods:
        tgrid, pgrid = grids(m, g)
        # ---------- tuning on seed 0
        cache = {}
        for tc in tgrid:
            if all((dname, m, key(tc), key(pc)) in tune_done for pc in pgrid):
                continue
            fn = f'runs_t/{dname}__{m}__{key(tc)}__s0.npz'
            t0 = time.time()
            if os.path.exists(fn):
                art = np.load(fn)['a']; tt = float(np.load(fn)['t'])
            else:
                art, tt = train(m, g, 0, tc)
                tt = tt if tt is not None else time.time() - t0
                np.savez_compressed(fn, a=art, t=tt)
            for pc in pgrid:
                Zp = decode(m, art, pc, g)
                sc = overlap_scores(g['Z'], Zp, g['A'])
                with open('results/tune.jsonl', 'a') as f:
                    f.write(json.dumps(dict(d=dname, m=m, tc=key(tc), pc=key(pc), tc_raw=str(tc), pc_raw=str(pc),
                                            qov=sc['mod'], onmi=sc['onmi'], t=tt)) + '\n')
            print(f'tune {dname} {m} {key(tc)} done ({tt:.1f}s)', flush=True)
        # ---------- select by Q_ov (label-free)
        rows = [r for r in load_jsonl('results/tune.jsonl') if r['d'] == dname and r['m'] == m]
        best = max(rows, key=lambda r: (r['qov'], -rows.index(r)))
        tc = eval(best['tc_raw']); pc = eval(best['pc_raw'])
        print(f'select {dname} {m}: {best["tc"]} | {best["pc"]}  Qov={best["qov"]:.4f}', flush=True)
        # ---------- final runs
        for s in range(nseeds):
            if (dname, m, s) in final_done:
                continue
            fn = f'runs_t/{dname}__{m}__{key(tc)}__s{s}.npz'
            t0 = time.time()
            if os.path.exists(fn):
                art = np.load(fn)['a']; tt = float(np.load(fn)['t'])
            elif m == 'DPCNCM' and s > 0:  # deterministic method: identical output for every seed
                art = np.load(f'runs_t/{dname}__{m}__{key(tc)}__s0.npz')['a']; tt = 0.0
            else:
                art, tt = train(m, g, s, tc)
                tt = tt if tt is not None else time.time() - t0
                np.savez_compressed(fn, a=art, t=tt)
            Zp = decode(m, art, pc, g)
            sc = overlap_scores(g['Z'], Zp, g['A'])
            with open('results/final.jsonl', 'a') as f:
                f.write(json.dumps(dict(d=dname, m=m, seed=s, tc=best['tc'], pc=best['pc'], t=tt, **sc)) + '\n')
            print(f'final {dname} {m} s{s} onmi={sc["onmi"]:.4f} qov={sc["mod"]:.4f} ({tt:.1f}s)', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]))
