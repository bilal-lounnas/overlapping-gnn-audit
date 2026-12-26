"""NOCD with and without the community test. Protocol: docs/06_nocd_comparison_protocol.md.
Usage: python experiments/nocd_comparison.py <real|mag|synthetic|null> [--timing dataset]
"""
import hashlib, json, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
warnings.filterwarnings("ignore"); ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/nocd_comparison"
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def synthetic(name, cfg, rep):
    from data import generators as g
    rng = np.random.default_rng([20261221, sum(map(ord, name)), rep]); N = 1000; th = g.degree_parameters(N, "cm", rng)
    if name in cfg["synthetic"]:
        pm = rng.permutation(N); T = np.zeros((N, 10), bool); T[pm, np.arange(N) % 10] = True
        for u in rng.choice(N, 300, False): T[u, rng.choice(np.where(~T[u])[0])] = True
        return g.logit_graph(N, cfg["synthetic"][name]["deg"], th, T, [3.] * 10, rng), N, T, None
    if name.startswith("rand_"):
        from data.load import load; E, N, _, _ = load(name[5:]); return g.randomise_degrees_fixed(E, N, rng), N, None, None
    return g.logit_graph(N, 10, th, np.zeros((N, 0), bool), [], rng), N, None, None


def test_family(S, B, C, N, cfg, seed):
    """Identifiability rule, then the conditional test with Benjamini-Yekutieli. Returns column indices and details."""
    from algorithms.identifiability import select_identifiable, lift
    from algorithms.multiple_testing import chains_needed, harmonic, step_up
    from algorithms.swap_test_fast import swap_test_fast
    cand = np.where(S.sum(0) >= cfg["min_size"])[0]
    if len(cand) == 0: return cand, cand, dict(candidates=0, identifiable=0)
    kept, _, frac = select_identifiable(S[:, cand], B, cfg["tau"]); ident = cand[kept]
    if len(ident) == 0: return ident, ident, dict(candidates=len(cand), identifiable=0)
    K = len(ident); R = chains_needed(K, cfg["alpha"]); o = swap_test_fast(C, B, S[:, ident], R, seed, cfg["alpha"] / harmonic(K), cfg["L_mult"]); rej = step_up(o["p"], cfg["alpha"])
    return ident, ident[rej], dict(candidates=len(cand), identifiable=K, R=R, L=o["L"], p=o["p"].round(6).tolist(), truncated=o["truncated"].tolist(), acceptance=o["acceptance"].round(4).tolist(), size=S[:, ident].sum(0).tolist(), rejected=rej.tolist(), lift=lift(S[:, ident], B, N).round(3).tolist(), rho=[round(float(frac[k]), 3) for k in kept])


def run(a):
    cfg, stage, name, rep, timing = a; import torch; torch.set_num_threads(1)
    from algorithms.splitting import split_edges; from models.nocd_adapter import fit, heldout_loss; from evaluation.metrics import scores
    t0 = time.time(); tick = {}; feat = "G"
    if stage in ("real", "mag"):
        from data.load import load; E, N, T, X = load(name); feat = cfg["real"][name][0]; X = X if feat == "X" else None
    else: E, N, T, X = synthetic(name, cfg, rep)
    B, C = split_edges(E, cfg["eps"], np.random.default_rng([1000 + rep, N])); tr = cfg["train"] | ({"max_epochs": 100} if timing else {}); th = cfg["threshold"]; ep = {}
    def F(tag, edges, K, **kw): t = time.time(); Z, i = fit(edges, N, K, X, seed=rep, **tr, **kw); tick[tag] = round(time.time() - t, 1); ep[tag] = i["epochs"]; return Z, i
    grid = cfg["K_grid_small"] if N < cfg["small_N"] else cfg["K_grid"]; Kmax = grid[-1]; cov, det = {}, {}
    ZB, iB = F("B_Kmax", B, Kmax); S = ZB > th; cov["2_nocd_B"] = S
    t = time.time(); ident, keep, det["Kmax"] = test_family(S, B, C, N, cfg, 5000 + rep); tick["test_Kmax"] = round(time.time() - t, 1); cov["2i_identifiable_only"] = S[:, ident]; cov["3_nocd_test"] = S[:, keep]
    if stage != "null":
        order = ident[np.argsort(-np.array(det["Kmax"].get("lift", [])), kind="stable")] if len(ident) else ident; cov["2l_top_lift"] = S[:, order[:len(keep)]]
        Z1, _ = F("all_Kmax", E, Kmax); cov["1_nocd_all"] = Z1 > th
        loss = {Kmax: heldout_loss(ZB, iB["eps"], C, B)}; fits = {Kmax: ZB}
        for K in grid[:-1]: Z, i = F(f"B_{K}", B, K); fits[K] = Z; loss[K] = heldout_loss(Z, i["eps"], C, B)
        Kh = min(loss, key=loss.get); cov["2h_heldout_K"] = fits[Kh] > th; cov["1h_heldout_K_all"] = cov["1_nocd_all"] if Kh == Kmax else F("all_heldoutK", E, Kh)[0] > th; det["heldout"] = dict(K=Kh, loss={str(k): round(v, 5) for k, v in loss.items()})
        cov["7_nocd_test_refit"] = F("refit", E, len(keep), init=(iB["state"], keep))[0] > th if len(keep) else np.zeros((N, 0), bool)
        Ks = T.shape[1]; cov["o1_all"] = F("all_true", E, Ks)[0] > th; So = F("B_true", B, Ks)[0] > th; t = time.time(); oi, ok, det["true"] = test_family(So, B, C, N, cfg, 6000 + rep); tick["test_true"] = round(time.time() - t, 1)
        cov["o2_B"] = So; cov["o2i_identifiable_only"] = So[:, oi]; cov["o3_test"] = So[:, ok]
    if timing: return dict(stage=stage, dataset=name, rep=rep, seconds=tick, epochs=ep)
    res = {}
    if T is not None:
        t = time.time(); res = {k: scores(v, T) for k, v in cov.items()}; rg = np.random.default_rng([7, rep])
        for tag, pool, n in (("2r_random_removal", S[:, ident], len(keep)), ("o2r_random_removal", So[:, oi], len(ok))):
            from evaluation.metrics import onmi; res[tag] = dict(onmi=float(np.mean([onmi(pool[:, rg.choice(pool.shape[1], n, False)], T) for _ in range(cfg["random_draws"])])) if n else 0., K_hat=n)
        tick["metrics"] = round(time.time() - t, 1)
    else: res = {k: dict(K_hat=int(v.any(0).sum()), coverage=float(v.any(1).mean())) for k, v in cov.items()}
    if stage == "synthetic":
        for k, v in cov.items():
            v = v[:, v.any(0)]; d = v.astype(float).T @ T; j = d / (v.sum(0)[:, None] + T.sum(0)[None] - d) if v.shape[1] else np.zeros((0, 10)); res[k]["unmatched_share"] = float((j.max(1) < .5).mean()) if len(j) else 0.
    (OUT / "covers").mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / "covers" / f"{name}_{rep}.npz", N=N, **{k: np.packbits(v, axis=0) for k, v in cov.items()})
    return dict(stage=stage, dataset=name, rep=rep, features=feat, N=N, edges=len(E), hidden=len(C), K_true=None if T is None else T.shape[1], Kmax=Kmax, metrics=res, test=det, seconds=tick, epochs=ep, total_seconds=round(time.time() - t0, 1))


def code_hash():
    h = hashlib.sha256()
    for f in sorted([*ROOT.glob("algorithms/*.py"), *ROOT.glob("evaluation/*.py"), ROOT / "models/nocd_adapter.py", ROOT / "data/generators.py", ROOT / "experiments/nocd_comparison.py", *(ROOT / "third_party/nocd_repo").rglob("*.py")]): h.update(f.read_bytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    raw = (ROOT / "configs/nocd_comparison.json").read_bytes(); cfg = json.loads(raw); stage = sys.argv[1]; timing = "--timing" in sys.argv
    if stage in ("real", "mag"): jobs = [(n, r) for n, (_, k) in cfg["real"].items() if n.startswith("mag") == (stage == "mag") for r in range(k)]
    elif stage == "synthetic": jobs = [(n, r) for n, c in cfg["synthetic"].items() for r in range(c["reps"])]
    else: jobs = [(n, r) for n, k in cfg["null"].items() for r in range(k)]
    if timing: jobs = [(n, 777) for n in sys.argv[3:]]
    jobs = [(cfg, stage, n, r, timing) for n, r in jobs]; OUT.mkdir(parents=True, exist_ok=True); tag = dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()); t = time.time()
    if stage == "real": jobs.sort(key=lambda j: j[2] not in ("fb_1912", "fb_1684"))
    with ProcessPoolExecutor(min(cfg["workers"], len(jobs))) as ex, open(os.devnull if timing else OUT / f"{stage}.jsonl", "w") as f:
        for q in as_completed([ex.submit(run, j) for j in jobs]):
            r = q.result(); f.write(json.dumps(r | tag) + "\n"); f.flush()
            if timing: print(r["dataset"], r["seconds"], flush=True)
    print(stage, "done", len(jobs), "runs, minutes", round((time.time() - t) / 60, 1), tag)
