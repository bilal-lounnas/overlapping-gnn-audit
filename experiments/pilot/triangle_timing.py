"""Timing and walk failures only, on separate seeds (777003). Prints no test outcome."""
import json, pathlib, sys, collections
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from experiments.triangle_gate import main
if __name__ == "__main__":
    c = json.loads((ROOT / "configs/triangle_gate.json").read_text()); reps = {k: v["reps"] for k, v in c["cells"].items()}; c["master_seed"] = 777003; tot = 0
    for v in c["cells"].values(): v["reps"] = 1 if v["deg"] == 30 else 2
    res = main(c, ROOT / "results/pilot/triangle_timing.tmp", {}); d = collections.defaultdict(list)
    for r in res: d[r["cell"]].append(r)
    for k, q in d.items(): s = sum(r["seconds"] for r in q) / len(q); tot += s * reps[k] / 5; print(k, round(s, 1), "s; transitivity", q[0]["transitivity"], "failed walks", [t for r in q for t, o in r["tests"].items() if o is None])
    print("estimated minutes", round(tot / 60, 1))
