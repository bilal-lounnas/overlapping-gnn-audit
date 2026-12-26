"""Stage 2, step A: do the detectors reproduce their published Facebook scores? Protocol: docs/12_stage2_protocol.md, section 3.
All edges, true K (as stored in the source file, empty communities included, as the authors do), 10 seeds, papers' settings.
Usage: python experiments/stage2/reproduction.py [--timing]"""
import json, os, pathlib, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
GRAPHS = ["fb_348", "fb_414", "fb_686", "fb_698", "fb_1684", "fb_1912"]
TARGET = {"dynaresgcn": [39.8, 58.02, 25.4, 51.0, 44.3, 40.1],       # arXiv 2210.11174, DynaResGCN-G table
          "ucode": [33.9, 59.5, 22.1, 34.9, 33.3, 33.1],              # Moradan et al. 2023, overlapping table
          "dsfocd": [38.3, 55.6, 18.1, 47.3, 36.9, 38.7]}             # dsfocd_repo/results/overlap.jsonl, AGF-OCD, mean of 10 seeds
DYN = dict(fb_348=(7, .40), fb_414=(2, .50), fb_686=(7, .35), fb_698=(5, .50), fb_1684=(3, .50), fb_1912=(3, .50))   # layers, threshold (paper)
def job(a):
    det, g, seed = a; from data.load import load; from models.detectors import detect; from evaluation.metrics import onmi
    E, N, T, X = load(g); K = int(np.load(ROOT / f"data/processed/{g}.npz")["K"]); kw = dict(layers=DYN[g][0], threshold=DYN[g][1]) if det == "dynaresgcn" else {}
    t = time.time(); S, info = detect(det, E, N, K, X if det != "dynaresgcn" else None, seed=seed, **kw)
    return dict(detector=det, graph=g, seed=seed, K=K, onmi=onmi(S, T), communities=int((S.sum(0) >= 1).sum()), epochs=info.get("epochs"), seconds=round(time.time() - t, 1))
if __name__ == "__main__":
    timing = "--timing" in sys.argv; jobs = [(d, g, s) for d in TARGET for g in (["fb_1912", "fb_1684"] if timing else GRAPHS) for s in (range(900, 901) if timing else range(10))]
    jobs.sort(key=lambda j: (j[1] not in ("fb_1912", "fb_1684"), j[0] != "dynaresgcn")); out = ROOT / ("results/stage2/timing.jsonl" if timing else "results/stage2/reproduction.jsonl"); R = []; t = time.time()
    with ProcessPoolExecutor(5) as ex, open(out, "w") as f:
        for q in as_completed([ex.submit(job, j) for j in jobs]): R.append(q.result()); f.write(json.dumps(R[-1]) + "\n"); f.flush(); print(R[-1], flush=True)
    print("minutes", round((time.time() - t) / 60, 1))
