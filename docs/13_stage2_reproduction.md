# Stage 2, step A: do the detectors reproduce their published scores?

Rule set in the [protocol](12_stage2_protocol.md) before any of these detectors was run: the mean over six Facebook graphs is at most 3 points of ONMI below the published value, and at least 4 of 6 graphs are within 5 points. 10 seeds per graph, 180 runs, no failure, 10 minutes on five cores.

| Detector | Mean gap (points) | Graphs within 5 | Verdict |
|---|---|---|---|
| NOCD-G (earlier run) | +1.1 | 6 of 6 | Reproduced |
| UCoDe (port, checked against the authors' code) | −0.3 | 5 of 6 | Reproduced |
| DSF-OCD | +0.9 | 6 of 6 | Reproduced |
| DynaResGCN-G | **−3.01** | 5 of 6 | **Not reproduced**, by 0.01 points |

**Three GNN detectors are reproduced, the minimum set in version 4.** Two caveats:

- DSF-OCD's targets are its authors' own per-seed results, from a manuscript under review.
- Three of the four share NOCD's training objective; UCoDe is the exception.

## Per graph (ONMI %, ours ± standard deviation over 10 seeds, then target)

| Graph | DynaResGCN-G | UCoDe | DSF-OCD |
|---|---|---|---|
| 348 | 34.5 ± 3.1 / 39.8 | 33.8 ± 3.0 / 33.9 | 38.6 ± 1.9 / 38.3 |
| 414 | 59.8 ± 4.6 / 58.0 | 64.6 ± 3.7 / 59.5 | 58.5 ± 1.7 / 55.6 |
| 686 | 22.3 ± 2.3 / 25.4 | 19.6 ± 1.8 / 22.1 | 17.6 ± 0.7 / 18.1 |
| 698 | 46.1 ± 2.2 / 51.0 | 32.2 ± 3.0 / 34.9 | 50.6 ± 2.8 / 47.3 |
| 1684 | 41.0 ± 2.2 / 44.3 | 33.5 ± 0.8 / 33.3 | 36.0 ± 3.9 / 36.9 |
| 1912 | 36.8 ± 1.3 / 40.1 | 31.3 ± 0.4 / 33.1 | 38.9 ± 0.8 / 38.7 |

## DynaResGCN

It misses the rule by 0.01 points and is below its targets on 5 of 6 graphs. Under the rule it is **not reproduced**; the rule is not changed after the fact. Possible reasons, none tested:

- its published settings were the best of a grid, apparently chosen on the same labels, which favours the published numbers
- our graphs drop the few isolated nodes, as for every detector here
- its random graph enlargement differs between library versions

It may still be run in step B, marked as not reproduced and not counted. That is for you to decide.

## Checks

- The UCoDe port matches the authors' code in output, loss and gradients, and over a 20-epoch training run (`tests/test_detectors.py`).
- DynaResGCN is deterministic for a fixed seed; its CPU replacement for a GPU helper gives identical matrices.
- SLPA, OSLOM and Leiden recover four planted groups. OSLOM reports a random graph as a single module holding every node.
- All 24 tests pass. Frozen files of earlier experiments and all downloaded files are unchanged.

## Reproduce

```
python -m pytest tests/test_detectors.py
python experiments/stage2/reproduction.py
python experiments/stage2/analyse_reproduction.py
```
