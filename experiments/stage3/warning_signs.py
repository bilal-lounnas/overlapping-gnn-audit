"""Stage 3: can a user notice false communities without the test? Protocol: docs/15_stage3_protocol.md. Config: configs/stage3.json.
Resumable: finished (mix, planted, rep, detector) jobs in the output file are skipped, if config and code are unchanged.
Usage: python experiments/stage3/warning_signs.py [--timing]
"""
import hashlib, json, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("TQDM_DISABLE", "1"); warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/stage3"
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def h(a): return hashlib.sha256(np.ascontiguousarray(a, np.int64).tobytes()).hexdigest()[:12]


def graph(cfg, mix, planted, rep):
    """E, effect, B, C, shuffled copies and seeds; the same for every detector."""
    from data import generators as g; from algorithms.splitting import split_edges
    m = cfg["mixes"][mix]; N = cfg["N"]; rng = np.random.default_rng([cfg["master_seed"], m["id"], planted, rep]); th = g.degree_parameters(N, "cm", rng); q = cfg["communities"]; eta = 0.
    T = np.zeros((N, 0), bool)
    if planted:
        eta = cfg["effects"][rep % len(cfg["effects"])]; T = np.zeros((N, q), bool); T[rng.permutation(N), np.arange(N) % q] = True
        for u in rng.choice(N, cfg["overlap_nodes"], False): T[u, rng.choice(np.where(~T[u])[0])] = True
    E = g.logit_graph(N, cfg["deg"], th, T, [eta] * T.shape[1], rng)
    if m["closure"]: E = g.close_triangles(E, N, m["closure"], rng)
    B, C = split_edges(E, cfg["eps"], rng); seeds = rng.integers(2**31, size=2 + cfg["seeds"] + cfg["copies"]).tolist()
    return E, T, eta, B, C, [g.randomise_degrees_fixed(E, N, rng) for _ in range(cfg["copies"])], seeds


def full_test(S, B, C, N, cfg, seed):
    """As stage 2's test, but every chain is run (no early stopping)."""
    from algorithms.identifiability import select_identifiable; from algorithms.multiple_testing import chains_needed, step_up
    from algorithms.swap_test_fast import swap_test_fast; from evaluation.signals import min_adjusted_by
    z = S.sum(0); S = S[:, (z >= cfg["min_size"]) & (z <= N / 2)]; kept = select_identifiable(S, B, cfg["tau"])[0] if S.shape[1] else []
    if not kept: return dict(candidates=S.shape[1], testable=0, certified=0, p=[], adjusted=None)
    p = swap_test_fast(C, B, S[:, kept], chains_needed(len(kept), cfg["alpha"]), seed, 1., cfg["L_mult"])["p"]
    return dict(candidates=S.shape[1], testable=len(kept), certified=int(step_up(p, cfg["alpha"]).sum()), p=p.tolist(), adjusted=min_adjusted_by(p))


def run(a):
    cfg, mix, planted, rep, det = a; t0 = time.time(); from models.detectors import detect; from evaluation.signals import heldout_gain, modularity; from evaluation.metrics import onmi
    from experiments.triangle_gate import transitivity
    N, K = cfg["N"], cfg["K"]; E, T, eta, B, C, X, s = graph(cfg, mix, planted, rep); tick = {}
    r = dict(mix=mix, planted=planted, rep=rep, detector=det, effect=eta, edges=len(E), graph_hash=h(E), split_hash=h(B), transitivity=transitivity(E, N), max_degree=int(np.bincount(E.ravel()).max()))
    def fit(edges, seed): S = np.asarray(detect(det, edges, N, K, None, seed=seed, **cfg["detectors"][det])[0], bool); return S[:, S.sum(0) >= cfg["min_size"]]
    if det == "oslom": S = fit(E, s[2]); r |= dict(oslom_alarm=bool((S.sum(0) <= N / 2).any()), communities=S.shape[1], seconds=round(time.time() - t0, 1)); return r
    t = time.time(); S = fit(B, s[0]); tick["fit"] = time.time() - t
    t = time.time(); r["test"] = full_test(S, B, C, N, cfg, s[1]); tick["test"] = time.time() - t
    t = time.time(); r["gain"] = heldout_gain(S, B, C, N, cfg["eps"]) if S.shape[1] else None; tick["gain"] = time.time() - t
    t = time.time(); F = [fit(E, q) for q in s[2:2 + cfg["seeds"]]]; r["agreement"] = float(np.mean([onmi(F[i], F[j]) for i in range(len(F)) for j in range(i)])); Q = [modularity(f, E, N) for f in F]
    q0 = [modularity(fit(x, q), x, N) for x, q in zip(X, s[2 + cfg["seeds"]:])]; tick["refits"] = time.time() - t
    r |= dict(communities=[S.shape[1]] + [f.shape[1] for f in F], modularity=Q[0], modularity_seeds=Q, modularity_copies=q0, modularity_z=float((Q[0] - np.mean(q0)) / max(np.std(q0, ddof=1), 1e-9)), above_all_copies=bool(Q[0] > max(q0)))
    if planted: r["onmi_truth"] = onmi(F[0], T)
    return r | dict(ticks={k: round(v, 1) for k, v in tick.items()}, seconds=round(time.time() - t0, 1))


def code_hash():
    x = hashlib.sha256()
    for p in sorted([*ROOT.glob("algorithms/*.py"), *ROOT.glob("evaluation/*.py"), ROOT / "models/detectors.py", ROOT / "models/nocd_adapter.py", ROOT / "data/generators.py", pathlib.Path(__file__).resolve()]): x.update(p.read_bytes())
    return x.hexdigest()[:16]


def done_jobs(path, tag):
    """Finished jobs. A last line cut by an interruption is dropped; a file from other code or settings is refused."""
    if not path.exists(): return set()
    R = []
    for l in path.read_text().splitlines():
        try: R.append(json.loads(l))
        except json.JSONDecodeError: pass
    if any((r["config_hash"], r["code_version"]) != tuple(tag.values()) for r in R): raise SystemExit("existing results come from other code or settings: " + str(path))
    tmp = path.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(r) + "\n" for r in R)); os.replace(tmp, path); return {(r["mix"], r["planted"], r["rep"], r["detector"]) for r in R}


def execute(cfg, keys, path, tag, log=20):
    old = done_jobs(path, tag); J = [k for k in keys if k not in old]; t = time.time(); print("jobs", len(J), "already done", len(old), tag, flush=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex, open(path, "a") as f:
        for n, q in enumerate(as_completed([ex.submit(run, (cfg, *k)) for k in J]), 1):
            r = q.result(); f.write(json.dumps(r | tag) + "\n"); f.flush()
            if n % log == 0: print(n, r["detector"], r["seconds"], "minutes", round((time.time() - t) / 60, 1), flush=True)
    print("done minutes", round((time.time() - t) / 60, 1), flush=True)


if __name__ == "__main__":
    raw = (ROOT / "configs/stage3.json").read_bytes(); cfg = json.loads(raw); tag = dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()); timing = "--timing" in sys.argv; OUT.mkdir(parents=True, exist_ok=True)
    keys = [(m, z, r, d) for d in cfg["detectors"] for r in ([900] if timing else range(100)) for m, v in cfg["mixes"].items() if timing or r < v["reps"] for z in (0, 1)]
    execute(cfg, keys, OUT / ("timing.jsonl" if timing else "runs.jsonl"), tag, 1 if timing else 20)
