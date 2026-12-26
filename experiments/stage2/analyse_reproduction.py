"""Reproduction rule (docs/12_stage2_protocol.md, section 3): mean over six graphs at most 3 points below the target,
and at least 4 of 6 graphs within 5 points of it (either direction)."""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from experiments.stage2.reproduction import GRAPHS, TARGET
R = [json.loads(l) for l in open(ROOT / "results/stage2/reproduction.jsonl")]; out = []
for d, tg in TARGET.items():
    m = [np.mean([100 * r["onmi"] for r in R if (r["detector"], r["graph"]) == (d, g)]) for g in GRAPHS]; sd = [np.std([100 * r["onmi"] for r in R if (r["detector"], r["graph"]) == (d, g)], ddof=1) for g in GRAPHS]
    n = [sum((r["detector"], r["graph"]) == (d, g) for r in R) for g in GRAPHS]; gap = np.array(m) - tg; ok = gap.mean() >= -3 and (np.abs(gap) <= 5).sum() >= 4
    out.append(dict(detector=d, reproduced=bool(ok), mean_gap=round(gap.mean(), 2), within5=int((np.abs(gap) <= 5).sum()), runs=n, ours=[round(x, 1) for x in m], sd=[round(x, 1) for x in sd], target=tg, gap=[round(x, 1) for x in gap],
                    seconds=round(float(np.mean([r["seconds"] for r in R if r["detector"] == d])), 1)))
    print(json.dumps(out[-1]))
json.dump(out, open(ROOT / "results/stage2/reproduction_summary.json", "w"), indent=1)
