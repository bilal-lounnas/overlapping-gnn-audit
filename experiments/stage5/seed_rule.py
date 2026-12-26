"""Stage 5: does "rerun and keep what comes back" work on real graphs? Protocol: docs/21_stage5_protocol.md. Config: configs/stage5.json.
Job (part, unit, rep, detector). Parts: A0, A1 twin graphs (shuffled half without / with triangle closure), B original graph, C shuffled copy.
Detector 'oslom' = OSLOM alone, part A only. Resumable: finished jobs are skipped if config and code are unchanged.
Usage: python experiments/stage5/seed_rule.py [--samples | --timing]     (--samples draws the Amazon and DBLP samples once)
"""
import hashlib, json, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("TQDM_DISABLE", "1"); warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); OUT = ROOT / "results/stage5"
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
PARTS = ("A0", "A1", "B", "C"); KEY = ("part", "unit", "rep", "detector")


def h(a): return hashlib.sha256(np.ascontiguousarray(a, np.int64).tobytes()).hexdigest()[:12]


def draw_samples(cfg):
    """Disjoint samples. Spare samples 900 and 901 (used in the design check) come first, so no main sample shares a node with them.
    A draw whose region ends before the wanted size is skipped."""
    from experiments.stage5.samples import sample, network
    for n in ("amazon", "dblp"):
        blocked = np.zeros(network(n)[0].shape[0], bool)
        def save(name, r): E, N, L, ids = sample(n, r, blocked=None if r == 900 else blocked); np.savez_compressed(OUT / f"samples/{n}_{name}.npz", E=E, N=N, L=L, ids=ids, draw=r); return ids
        spare = [sample(n, r)[3] for r in (900, 901)]; [save(r, r) for r in (900,)]; blocked[np.concatenate(spare)] = True; got, r = 0, 0
        while got < cfg["units"][n]:
            if r > 200: raise RuntimeError("not enough disjoint samples")
            try: blocked[save(got, r)] = True; got += 1
            except RuntimeError: pass
            r += 1
        print(n, "draws", r, "accepted", got, flush=True)


def original(unit, rep):
    """Edges, N and labels with 3 members up to half the graph."""
    if unit.startswith("fb"): from data.load import load; E, N, L, _ = load(unit)
    else: z = np.load(OUT / f"samples/{unit}_{rep}.npz"); E, N, L = z["E"], int(z["N"]), z["L"]
    k = L.sum(0); return np.sort(np.asarray(E, np.int64), 1), N, L[:, (k >= 3) & (k <= N / 2)]


def graph(cfg, part, unit, rep):
    """Edges, number of nodes, labels (padded to the twin), original N, K, seeds, rng."""
    from experiments.stage5.twins import twin; from data.generators import randomise_degrees_fixed
    E, N, L = original(unit, rep); rng = np.random.default_rng([cfg["master_seed"], PARTS.index(part), list(cfg["units"]).index(unit), rep]); M = N
    if part[0] == "A": E, M = twin(E, N, rng, cfg["closure"][part], cfg["mix"]); L = np.r_[L, np.zeros_like(L)]
    elif part == "C": E = randomise_degrees_fixed(E, N, rng)
    return E, M, L, N, cfg["K_small"] if N < cfg["small"] else cfg["K"], rng.integers(2**31, size=5 + cfg["runs"]).tolist(), rng


def stability(F):
    """For each run, the mean over the other runs of each community's best F1."""
    from experiments.stage4.rules import f1
    return [np.mean([f1(S, O).max(1) if O.shape[1] else np.zeros(S.shape[1]) for j, O in enumerate(F) if j != i], 0) for i, S in enumerate(F)]


def test_decisions(S, B, C, N, cfg, seed):
    """Our test with Benjamini-Yekutieli; chains stop early when the decision is certain (as in stage 2)."""
    from algorithms.identifiability import select_identifiable; from algorithms.multiple_testing import chains_needed, harmonic, step_up; from algorithms.swap_test_fast import swap_test_fast
    out = np.zeros(S.shape[1], bool); kept = select_identifiable(S, B, cfg["tau"])[0] if S.shape[1] else []
    if kept: out[np.array(kept)[step_up(swap_test_fast(C, B, S[:, kept], chains_needed(len(kept), cfg["alpha"]), seed, cfg["alpha"] / harmonic(len(kept)), cfg["L_mult"])["p"], cfg["alpha"])]] = True
    return out


def run(a):
    cfg, part, unit, rep, det = a; t0 = time.time(); from models.detectors import detect; from algorithms.splitting import split_edges; from algorithms.multiple_testing import step_up; from evaluation.metrics import scores; from experiments.stage4 import rules as ru; from experiments.stage4.single_communities import oslom_hint
    E, M, L, N, K, s, rng = graph(cfg, part, unit, rep); r = dict(part=part, unit=unit, rep=rep, detector=det, N=M, edges=len(E), graph_hash=h(E), label_sizes=L.sum(0).tolist()); tick = {}
    def ok(S): z = S.sum(0); return S[:, (z >= cfg["min_size"]) & (z <= M / 2)]
    def fit(e, q): return ok(np.asarray(detect(det, e, M, K, None, seed=q, **cfg["detectors"][det])[0], bool))
    def desc(S): F = ru.f1(S, L); return dict(size=S.sum(0).tolist(), shuffled=(S[N:].sum(0) / np.maximum(S.sum(0), 1)).round(4).tolist() if part[0] == "A" else None, best=(F.max(1) if L.shape[1] else np.zeros(S.shape[1])).round(4).tolist(), match=[np.where(f >= cfg["real_f1"])[0].tolist() for f in F])
    def quality(S): return {k: float(v) for k, v in scores(S, L).items()} if S.shape[1] else None
    def timed(n, f): t = time.time(); o = f(); tick[n] = round(time.time() - t, 1); return o
    if det == "oslom": S = ok(timed("oslom", lambda: np.asarray(detect("oslom", E, M, None, None, seed=s[0], extra=("-singlet",))[0], bool))); return r | dict(oslom_alone=desc(S), quality=dict(oslom_alone=quality(S)), ticks=tick, seconds=round(time.time() - t0, 1))
    F = timed("fits", lambda: [fit(E, q) for q in s[:cfg["runs"]]]); st = stability(F); r["runs"] = [desc(S) | dict(stability=x.tolist()) for S, x in zip(F, st)]; r["cover_hash"] = [h(S) for S in F]
    if part != "C": r["quality"] = dict(none=quality(F[0]), seed=quality(F[0][:, st[0] > cfg["cutoff"]]))
    if part[0] == "A":
        B, C = split_edges(E, cfg["eps"], rng); r["split_hash"] = h(B); S = timed("fit_split", lambda: fit(B, s[-1])); r["split"] = desc(S) | dict(poisson=(step_up(ru.poisson_tail(S, C, M), cfg["alpha"]) if S.shape[1] else np.zeros(0, bool)).tolist(), test=timed("test", lambda: test_decisions(S, B, C, M, cfg, s[-2])).tolist())
        r["oslom_hint"] = desc(ok(timed("oslom", lambda: oslom_hint(E, F[0], s[-3]))))
    return r | dict(ticks=tick, seconds=round(time.time() - t0, 1))


def code_hash():
    x = hashlib.sha256()
    for p in sorted([*ROOT.glob("algorithms/*.py"), *ROOT.glob("evaluation/*.py"), ROOT / "models/detectors.py", ROOT / "models/nocd_adapter.py", ROOT / "data/generators.py", ROOT / "data/load.py", ROOT / "experiments/stage4/rules.py", ROOT / "experiments/stage4/single_communities.py", *[ROOT / "experiments/stage5" / f for f in ("samples.py", "twins.py", "seed_rule.py", "analyse_seed_rule.py")], *(OUT / "samples").glob("*.npz")]): x.update(p.read_bytes())
    return x.hexdigest()[:16]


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


def all_jobs(cfg, reps=None):
    J = [(p, u, r, d) for p in PARTS for d in [*cfg["detectors"], *(["oslom"] if p[0] == "A" else [])] for u, n in cfg["units"].items() for r in (reps(u) if reps else range(n))]
    slow = {"fb_1912": 0, "dblp": 1, "amazon": 1, "fb_1684": 1}; return sorted(J, key=lambda j: (j[3] != "nocd", slow.get(j[1], 2)))


if __name__ == "__main__":
    raw = (ROOT / "configs/stage5.json").read_bytes(); cfg = json.loads(raw)
    if "--samples" in sys.argv: draw_samples(cfg); raise SystemExit
    tag = dict(config_hash=hashlib.sha256(raw).hexdigest()[:16], code_version=code_hash())
    if "--timing" in sys.argv:                                                   # spare graphs; A0 costs as much as A1, C as much as B
        execute(cfg, [j for j in all_jobs(cfg | dict(units={u: 1 for u in cfg["units"]}), lambda u: [900]) if j[0] in ("A1", "B") and j[1] not in ("fb_348", "fb_686", "fb_698")], OUT / "timing.jsonl", tag, 5)
    else: execute(cfg, all_jobs(cfg), OUT / "runs.jsonl", tag)
