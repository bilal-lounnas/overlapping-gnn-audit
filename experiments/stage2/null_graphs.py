"""Stage 2, step B: do detectors report communities on graphs without any, and does the test certify them?
Protocol: docs/12_stage2_protocol.md, sections 4-6. Families and settings: configs/stage2_null.json.
Every detector sees the same graph and the same 80% split (checked through the hashes stored with each run).
Usage: python experiments/stage2/null_graphs.py            (all runs, results/stage2/null.jsonl)
       python experiments/stage2/null_graphs.py --timing   (one graph per family on other seeds, results/stage2/null_timing.jsonl)
"""
import hashlib, json, os, pathlib, sys, time, traceback, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("TQDM_DISABLE", "1"); warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/stage2"
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def graph(cfg, fam, rep):
    """Edges, N, truth (or None), fitting graph B, hidden graph C, detector seed, test seed. Same for every detector."""
    from data import generators as g; from data.load import load; from algorithms.splitting import split_edges
    f = cfg["families"][fam]; rng = np.random.default_rng([cfg["master_seed"], f["id"], rep]); T = None
    if fam == "real": raise ValueError("the real family is indexed by (source, rep): use real_graph")
    if fam == "rand":
        E, N, _, _ = load(f["sources"][(rep // 20) % len(f["sources"])]); E = g.randomise_degrees_fixed(E, N, rng)
    else:
        N = f["N"]; th = g.degree_parameters(N, f["kind"], rng)
        if fam == "planted":
            pm = rng.permutation(N); T = np.zeros((N, f["communities"]), bool); T[pm, np.arange(N) % f["communities"]] = True
            for u in rng.choice(N, f["overlap_nodes"], False): T[u, rng.choice(np.where(~T[u])[0])] = True
            E = g.logit_graph(N, f["deg"], th, T, [f["eta"]] * f["communities"], rng)
        else:
            E = g.logit_graph(N, f["deg"], th, np.zeros((N, 0), bool), [], rng)
            if f.get("closure"): E = g.close_triangles(E, N, f["closure"], rng)
    B, C = split_edges(E, cfg["eps"], rng); return E, N, T, B, C, int(rng.integers(2**31)), int(rng.integers(2**31))


def real_graph(cfg, src, rep):
    from data.load import load; from algorithms.splitting import split_edges
    f = cfg["families"]["real"]; rng = np.random.default_rng([cfg["master_seed"], f["id"], f["sources"].index(src), rep]); E, N, T, _ = load(src)
    B, C = split_edges(E, cfg["eps"], rng); return E, N, T, B, C, int(rng.integers(2**31)), int(rng.integers(2**31))


def h(a): return hashlib.sha256(np.ascontiguousarray(a, np.int64).tobytes()).hexdigest()[:12]


def test(S, B, C, N, cfg, seed, node=False):
    """Identifiability rule on B, then the conditional test with Benjamini-Yekutieli, as in the NOCD comparison."""
    from algorithms.identifiability import select_identifiable
    from algorithms.multiple_testing import chains_needed, harmonic, step_up
    from algorithms.swap_test_fast import swap_test_fast
    if S.shape[1] == 0: return dict(identifiable=0, certified=0)
    kept, _, frac = select_identifiable(S, B, cfg["tau"])
    if not kept: return dict(identifiable=0, certified=0)
    F = S[:, kept]; K = len(kept); R = chains_needed(K, cfg["alpha"]); stop = cfg["alpha"] / harmonic(K); t = time.time()
    o = swap_test_fast(C, B, F, R, seed, stop, cfg["L_mult"]); rej = step_up(o["p"], cfg["alpha"])
    out = dict(identifiable=K, kept=kept, rho=[round(float(frac[k]), 3) for k in kept], R=R, p=o["p"].round(6).tolist(), certified=int(rej.sum()), certified_idx=[kept[i] for i in np.where(rej)[0]], test_seconds=round(time.time() - t, 1))
    if node:
        from algorithms.triangle_test_node import node_triangle_test
        t = time.time()
        try:
            n = node_triangle_test(C, B, F, R, seed, stop, cfg["node_test"]["L_mult"], float("inf"), 1); rn = step_up(n["p"], cfg["alpha"])
            out["node"] = dict(p=n["p"].round(6).tolist(), certified=int(rn.sum()), moved=round(float(n["moved"].mean()), 4), seconds=round(time.time() - t, 1))
        except RuntimeError as e: out["node"] = dict(error=str(e)[:300])
    return out


def run(a):
    cfg, fam, rep, det, src = a; t0 = time.time(); d = cfg["detectors"][det]; f = cfg["families"][fam]; K = f.get("K", cfg["K"])
    E, N, T, B, C, dseed, tseed = real_graph(cfg, src, rep) if fam == "real" else graph(cfg, fam, rep)
    rec = dict(family=fam, rep=rep, source=src if fam == "real" else (f["sources"][(rep // 20) % len(f["sources"])] if fam == "rand" else None), detector=det, K=K if d["uses_K"] else None,
               N=N, edges=len(E), hidden=len(C), graph_hash=h(E), split_hash=h(B), error=None)
    try:
        from models.detectors import detect
        t = time.time(); S, info = detect(det, B, N, K, None, seed=dseed, **d["settings"]); rec["fit_seconds"] = round(time.time() - t, 1); rec["epochs"] = info.get("epochs")
    except Exception:
        rec["error"] = traceback.format_exc()[-1500:]; rec["alarm"] = False; rec["alarm_after_test"] = False; rec["seconds"] = round(time.time() - t0, 1); return rec
    S = np.asarray(S, bool); size = S.sum(0); cand = np.where((size >= cfg["min_size"]) & (size <= N / 2))[0]; big = size >= cfg["min_size"]
    from algorithms.identifiability import lift
    rec |= dict(reported=int(S.shape[1]), communities3=int(big.sum()), coverage=round(float(S[:, big].any(1).mean()), 4), whole_graph=int((size > N / 2).sum()),
                alarm=bool(len(cand)), candidates=int(len(cand)), sizes=size[cand].tolist(), lift=lift(S[:, cand], B, N).round(3).tolist() if len(cand) else [])
    if T is not None:
        from evaluation.metrics import onmi; rec["onmi"] = round(float(onmi(S[:, size > 0], T)), 4) if (size > 0).any() else 0.
    try:
        r = test(S[:, cand], B, C, N, cfg, tseed, node=f.get("node_test", False)); rec["test"] = r; rec["alarm_after_test"] = r["certified"] > 0
        if "node" in r and "certified" in r["node"]: rec["alarm_after_node_test"] = r["node"]["certified"] > 0
    except Exception:
        rec["error"] = "test: " + traceback.format_exc()[-1500:]; rec["alarm_after_test"] = None
    (OUT / "null_covers").mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / "null_covers" / f"{fam}_{src or ''}_{rep}_{det}.npz", S=np.packbits(S, axis=0), N=N)
    rec["seconds"] = round(time.time() - t0, 1); return rec


def jobs(cfg, timing):
    J = []
    for fam, f in cfg["families"].items():
        for det, d in cfg["detectors"].items():
            if f.get("only_K_methods") and not d["uses_K"]: continue
            if fam == "real": J += [(cfg, fam, r, det, s) for s in f["sources"] for r in ([900] if timing else range(f["reps"]))]
            elif timing: J += [(cfg, fam, 900 + 20 * i, det, None) for i in range(5 if fam == "rand" else 1)] if fam in ("er", "ht", "rand", "tri") else []
            else: J += [(cfg, fam, r, det, None) for r in range(f["reps"])]
    if timing: J = [j for j in J if j[1] != "real" or j[4] in ("fb_1912", "fb_414")]
    slow = {"dynaresgcn": 0, "nocd": 1, "oslom": 2}; J.sort(key=lambda j: (slow.get(j[3], 3), j[1] == "real" and j[4] not in ("fb_1912", "fb_1684")))
    return J


def code_hash():
    x = hashlib.sha256()
    for p in sorted([*ROOT.glob("algorithms/*.py"), *ROOT.glob("evaluation/*.py"), ROOT / "models/detectors.py", ROOT / "models/nocd_adapter.py", ROOT / "data/generators.py", ROOT / "data/load.py", ROOT / "experiments/stage2/null_graphs.py", ROOT / "third_party/oslom_build/oslom_undir.exe"]): x.update(p.read_bytes())
    return x.hexdigest()[:16]


if __name__ == "__main__":
    timing = "--timing" in sys.argv; raw = (ROOT / "configs/stage2_null.json").read_bytes(); cfg = json.loads(raw); J = jobs(cfg, timing)
    tag = dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()); out = OUT / ("null_timing.jsonl" if timing else "null.jsonl"); t = time.time(); n = 0
    print("jobs", len(J), tag, flush=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex, open(out, "w") as fh:
        for q in as_completed([ex.submit(run, j) for j in J]):
            r = q.result(); n += 1; fh.write(json.dumps(r | tag) + "\n"); fh.flush()
            if timing or n % 50 == 0: print(n, r["family"], r["detector"], r.get("fit_seconds"), r.get("seconds"), "error" if r["error"] else "", "minutes", round((time.time() - t) / 60, 1), flush=True)
    print("done", n, "minutes", round((time.time() - t) / 60, 1), flush=True)
