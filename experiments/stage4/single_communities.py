"""Stage 4: which single communities can be trusted? Protocol: docs/19_stage4_protocol.md. Config: configs/stage4.json.
Job (part, set, rep, detector): part 'rules' computes T, R1-R5, R7-R9; part 'qs' computes R6 (25 random copies).
Resumable: finished jobs are skipped if config and code are unchanged.
Usage: python experiments/stage4/single_communities.py [--timing]
"""
import hashlib, json, os, pathlib, subprocess, sys, tempfile, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("TQDM_DISABLE", "1"); warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/stage4"
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


def h(a): return hashlib.sha256(np.ascontiguousarray(a, np.int64).tobytes()).hexdigest()[:12]


def graph(cfg, st, rep):
    from experiments.stage4.design_check import graph as model; from algorithms.splitting import split_edges
    eta = 0. if st == "tune" else cfg["effects"][rep % len(cfg["effects"])]; E, T, P = model(eta, rep, cfg["sets"][st]["closure"], cfg["N"], cfg["deg"]); rng = np.random.default_rng([cfg["master_seed"], int(10 * eta), rep, 1])
    B, C = split_edges(E, cfg["eps"], rng); return E, (T & False if st == "tune" else T), eta, P, B, C, rng.integers(2**31, size=4 + cfg["seeds"] + cfg["copies"]).tolist(), rng


def test_p(S, B, C, N, cfg, seed):
    """Our test: p-values (all chains run), None for communities that fail the identifiability rule."""
    from algorithms.identifiability import select_identifiable; from algorithms.multiple_testing import chains_needed; from algorithms.swap_test_fast import swap_test_fast
    kept = select_identifiable(S, B, cfg["tau"])[0] if S.shape[1] else []; out = [None] * S.shape[1]
    if kept:
        for k, p in zip(kept, swap_test_fast(C, B, S[:, kept], chains_needed(len(kept), cfg["alpha"]), seed, 1., cfg["L_mult"])["p"]): out[k] = float(p)
    return out


def oslom_hint(E, S, seed):
    """OSLOM started from the given groups only (no extra runs); homeless nodes stay single. Returns its modules."""
    from models.detectors import TP
    if not S.shape[1]: return S
    with tempfile.TemporaryDirectory() as d:
        np.savetxt(os.path.join(d, "n.dat"), E, fmt="%d"); open(os.path.join(d, "h.dat"), "w").write("".join(" ".join(map(str, np.where(s)[0])) + "\n" for s in S.T))
        r = subprocess.run([str(TP / "oslom_build/oslom_undir.exe"), "-f", "n.dat", "-uw", "-seed", str(1 + seed % 2**30), "-hint", "h.dat", "-r", "0", "-hr", "0", "-singlet"], cwd=d, capture_output=True, text=True, timeout=3600)
        if r.returncode: raise RuntimeError("OSLOM failed: " + r.stderr[-300:])
        L = open(os.path.join(d, "n.dat_oslo_files", "tp")).read().splitlines()
    M = [list(map(int, L[i + 1].split())) for i, l in enumerate(L) if l.startswith("#module")]; O = np.zeros((len(S), len(M)), bool)
    for k, m in enumerate(M): O[m, k] = True
    return O


def run(a):
    cfg, part, st, rep, det = a; t0 = time.time(); N = cfg["N"]; tick = {}
    from models.detectors import detect; from experiments.stage4 import rules as ru; from experiments.stage4.design_check import degrees_only; from algorithms.identifiability import lift; from data.generators import randomise_degrees_fixed
    import scipy.sparse as sp
    E, T, eta, P, B, C, s, rng = graph(cfg, st, rep); Q = degrees_only(P); seeds = s[4:4 + cfg["seeds"]]; r = dict(part=part, set=st, rep=rep, detector=det, effect=eta, edges=len(E), graph_hash=h(E), split_hash=h(B))
    def ok(S): z = S.sum(0); return S[:, (z >= cfg["min_size"]) & (z <= N / 2)]
    def fit(e, q): return ok(np.asarray(detect(det, e, N, cfg["K"], None, seed=q, **cfg["detectors"][det])[0], bool))
    def types(S): x = S.astype(float); return dict(size=S.sum(0).tolist(), excess=(np.einsum("ik,ik->k", x, P @ x) / np.einsum("ik,ik->k", x, Q @ x)).round(5).tolist(), f1=ru.f1(S, T).round(5).tolist())
    def timed(n, f): t = time.time(); o = f(); tick[n] = round(tick.get(n, 0) + time.time() - t, 1); return o
    SE = timed("fit_all", lambda: fit(E, seeds[0])); r["cover_hash"] = h(SE)
    if part == "qs":
        q0, v0 = [], []
        for q in s[4 + cfg["seeds"]:]:
            X = randomise_degrees_fixed(E, N, rng); a_, b_ = ru.quality_size(timed("fit_copies", lambda: fit(X, q)), X, N); q0 += a_.tolist(); v0 += b_.tolist()
        p = ru.qs_p(*ru.quality_size(SE, E, N), np.array(q0), np.array(v0)) if len(q0) > 2 else np.ones(SE.shape[1]); r["all"] = types(SE) | dict(R6=p.tolist()); r["null_communities"] = len(q0)
        return r | dict(ticks=tick, seconds=round(time.time() - t0, 1))
    S = timed("fit_split", lambda: fit(B, s[0])); k = S.shape[1]
    r["split"] = types(S) | dict(T=timed("T", lambda: test_p(S, B, C, N, cfg, s[1])), R1=lift(S, B, N).tolist(), R2=lift(S, C, N).tolist(), R3=ru.poisson_tail(S, C, N).tolist(), R4=timed("R4", lambda: ru.leave_one_out_gain(S, B, C, N, cfg["eps"])).tolist())
    F = [timed("fit_all", lambda: fit(E, q)) for q in seeds[1:]]; r5 = np.mean([ru.f1(SE, f).max(1) if f.shape[1] else np.zeros(SE.shape[1]) for f in F], 0)
    A = sp.csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (N, N)); A = (A + A.T).tocsr(); r9 = np.random.default_rng(s[2])
    r["all"] = types(SE) | dict(R5=r5.tolist(), R8=[ru.config_tail(E, c) for c in SE.T], R9=timed("R9", lambda: [ru.focs(A, c, r9, outside=False) for c in SE.T]))
    r["oslom"] = types(ok(timed("R7", lambda: oslom_hint(E, SE, s[3])))); return r | dict(ticks=tick, seconds=round(time.time() - t0, 1))


def code_hash():
    x = hashlib.sha256()
    for p in sorted([*ROOT.glob("algorithms/*.py"), *ROOT.glob("evaluation/*.py"), ROOT / "models/detectors.py", ROOT / "models/nocd_adapter.py", ROOT / "data/generators.py", *[ROOT / "experiments/stage4" / f for f in ("rules.py", "design_check.py", "single_communities.py", "analyse_single_communities.py")]]): x.update(p.read_bytes())
    return x.hexdigest()[:16]


KEY = ("part", "set", "rep", "detector")
def done_jobs(path, tag):
    if not path.exists(): return set()
    R = []
    for l in path.read_text().splitlines():
        try: R.append(json.loads(l))
        except json.JSONDecodeError: pass                                        # line cut by an interruption
    if any((r["config_hash"], r["code_version"]) != tuple(tag.values()) for r in R): raise SystemExit("existing results come from other code or settings: " + str(path))
    tmp = path.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(r) + "\n" for r in R)); os.replace(tmp, path); return {tuple(r[k] for k in KEY) for r in R}


def execute(cfg, keys, path, tag, log=20):
    old = done_jobs(path, tag); J = [k for k in keys if k not in old]; t = time.time(); print("jobs", len(J), "already done", len(old), tag, flush=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex, open(path, "a") as f:
        for n, q in enumerate(as_completed([ex.submit(run, (cfg, *k)) for k in J]), 1):
            r = q.result(); f.write(json.dumps(r | tag) + "\n"); f.flush()
            if n % log == 0: print(n, *[r[k] for k in KEY], r["seconds"], "minutes", round((time.time() - t) / 60, 1), flush=True)
    print("done minutes", round((time.time() - t) / 60, 1), flush=True)


def all_jobs(cfg):
    """Tuning set first, then R6's check, then the rest; slow detector first inside each block."""
    c = cfg["sets"]; D = list(cfg["detectors"])
    return [("rules", s, c[s]["first"] + r, d) for s in ("tune",) for d in D for r in range(c[s]["reps"])] + [("qs", "tune", r, d) for d in D for r in range(c["tune"]["qs"])] + [("rules", s, c[s]["first"] + r, d) for s in ("main", "tri") for d in D for r in range(c[s]["reps"])] + [("qs", "main", r, d) for d in D for r in range(c["main"]["qs"])]


if __name__ == "__main__":
    raw = (ROOT / "configs/stage4.json").read_bytes(); cfg = json.loads(raw); tag = dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash()); timing = "--timing" in sys.argv; OUT.mkdir(parents=True, exist_ok=True)
    if timing:                                                                   # spare graphs: effects 2, 3, 4 = reps 900, 901, 902; 5 random copies instead of 25
        cfg = cfg | dict(copies=5); K = [(p, "main", r, d) for d in cfg["detectors"] for p in ("rules", "qs") for r in (900, 901, 902)]; execute(cfg, K, OUT / "timing.jsonl", tag, 1)
    else: execute(cfg, all_jobs(cfg), OUT / "runs.jsonl", tag)
