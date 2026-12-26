"""Can the adapter reproduce NOCD's published ONMI (paper settings, true K, all edges)? No comparison arm is run here."""
import json, pathlib, sys, time, os
os.environ["OMP_NUM_THREADS"] = "1"; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from concurrent.futures import ProcessPoolExecutor, as_completed
PAPER = dict(fb_348=(34.7, 36.4), fb_414=(56.3, 59.8), fb_686=(20.6, 21.0), fb_698=(49.3, 41.7), fb_1684=(34.7, 26.1), fb_1912=(36.8, 35.6), mag_cs=(34.2, 50.2), mag_eng=(18.4, 39.1))
def job(a):
    import torch; torch.set_num_threads(1)
    from data.load import load; from models.nocd_adapter import fit; from evaluation.metrics import onmi
    d, f, s = a; E, N, T, X = load(d); K = {"fb_698": 13}.get(d, T.shape[1]); t = time.time(); Z, i = fit(E, N, K, X if f == "X" else None, seed=s, max_epochs=5000, check=50)
    return dict(dataset=d, features=f, seed=s, K=K, onmi=onmi(Z > .5, T), epochs=i["epochs"], seconds=round(time.time() - t, 1))
if __name__ == "__main__":
    import numpy as np; jobs = [(d, f, s) for d in PAPER for f in "GX" for s in range(100, 103 if d[0] == "m" else 110)]; jobs.sort(key=lambda j: j[0][0] != "m"); out = ROOT / "results/nocd_reproduction.jsonl"; R = []
    with ProcessPoolExecutor(5) as ex, open(out, "w") as h:
        for q in as_completed([ex.submit(job, j) for j in jobs]): R.append(q.result()); h.write(json.dumps(R[-1]) + "\n"); h.flush()
    for d in PAPER:
        for k, f in enumerate("GX"):
            v = [r for r in R if (r["dataset"], r["features"]) == (d, f)]; o = [100 * r["onmi"] for r in v]; print(d, f, "ours %.1f +- %.1f (n=%d)" % (np.mean(o), np.std(o, ddof=1), len(o)), "paper", PAPER[d][k], "epochs", int(np.median([r["epochs"] for r in v])), "sec", np.median([r["seconds"] for r in v]))
