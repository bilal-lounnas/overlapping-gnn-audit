# Stage 5 results: "rerun and keep what comes back" is not supported

[Protocol](21_stage5_protocol.md) frozen before the run. 700 runs in 5.4 hours, no errors, no frozen file changed, all rules saw the same graphs. No partial result was opened. The frozen analysis was run once; all 336 table cells (error rate, retention, false count) were recomputed with separate code and agree.

## Decision

**Not supported for NOCD, UCoDe and DSF-OCD. No unit passes for any detector (0 of 8).** The paper cannot recommend the seed rule.

**My expectation was wrong.** I expected the error rate to pass. It fails on all six Facebook graphs, for all three detectors.

## Two opposite failures

False discovery rate / retention of the seed rule, in %. Limits: at most 10, at least 80.

| Unit | NOCD, degrees only | NOCD, triangles | UCoDe, degrees only | UCoDe, triangles | DSF-OCD, degrees only | DSF-OCD, triangles |
|---|---|---|---|---|---|---|
| fb_348 | 33 / 95 | 17 / 98 | 50 / 96 | 50 / 96 | 29 / 93 | 31 / 92 |
| fb_414 | 26 / 99 | 41 / 99 | 28 / 100 | 29 / 100 | 29 / 100 | 30 / 100 |
| fb_686 | 37 / 99 | 40 / 100 | 38 / 97 | 38 / 96 | 29 / 95 | 30 / 98 |
| fb_698 | 58 / 100 | 59 / 100 | 30 / 96 | 30 / 95 | 43 / 100 | 53 / 100 |
| fb_1684 | 19 / 95 | 11 / 85 | 34 / 79 | 34 / 88 | 19 / 92 | 22 / 91 |
| fb_1912 | 17 / 98 | 17 / 96 | 27 / 89 | 28 / 84 | 19 / 90 | 23 / 92 |
| Amazon | 1 / 41 | 0 / 45 | 0 / 84 | 3 / 76 | 2 / 42 | 0 / 42 |
| DBLP | 0 / 32 | 0 / 30 | 3 / 69 | 20 / 68 | 0 / 23 | 0 / 22 |

- **Facebook: too permissive.** The rule keeps nearly all labelled communities, but also many false ones.
- **Amazon and DBLP: too strict for NOCD and DSF-OCD.** Almost no false community survives, but 55-78% of the labelled ones are lost. For UCoDe the loss is 16-32%.
- **Triangles are not the main cause.** Both versions of the twin graphs fail in much the same way. One exception: UCoDe on DBLP, where errors rise from 3% to 20%.

## A weakness of the twin graphs (exploratory, found after the verdict)

Each half has only 10% of its edges crossing to the other, so **the shuffled half is itself a visible cluster**. A detector that reports the whole half is then counted as wrong, although it found something that is there. The protocol did not foresee this; it only warned that the shuffled half might be easy to recognise.

- **UCoDe on Facebook:** 77-100% of the surviving false groups cover more than half of the shuffled half. Its Facebook error rates above are mostly this artefact.
- **NOCD and DSF-OCD on Facebook:** 0-33% and 3-55%. The artefact explains only part.

Units passing if large false groups are left out:

| Left out | NOCD | UCoDe | DSF-OCD |
|---|---|---|---|
| Nothing (protocol) | 0 | 0 | 0 |
| Covering over half of the shuffled half | 0 | 4 | 0 |
| Covering over a quarter | 2 | 5 | 4 |

**"Supported" needs 7, and no detector reaches it in any version.** With so few false groups left, some units might no longer count as evaluable, so this check cannot say whether the formal verdict would be "not supported" or "open". The lost labelled communities on Amazon and DBLP do not depend on this artefact.

**Part C does not have this problem**, because there the whole graph is shuffled. The rule still keeps something in many cases:

| Runs in which at least one group is kept, in % | NOCD | UCoDe | DSF-OCD |
|---|---|---|---|
| fb_348, 414, 686, 698 | 100 | 93-100 | 80-100 |
| fb_1684, fb_1912 | 53, 100 | 0, 0 | 27, 0 |
| Amazon, DBLP | 50, 30 | 47, 63 | 40, 17 |

**So stable is not the same as true**, even without the artefact. fb_698, the smallest graph (61 nodes), is the worst: 13-16 groups kept per run, where nothing exists.

## Other rules (descriptive)

Mean false discovery rate over the 8 units, in %, degrees only / triangles; then units passing both limits in both versions:

| Rule | NOCD | UCoDe | DSF-OCD |
|---|---|---|---|
| No rule | 45 / 46, 0 | 43 / 43, 0 | 40 / 40, 0 |
| Seed rule, 0.70 | 24 / 23, 0 | 26 / 29, 0 | 21 / 24, 0 |
| Seed rule, cut-off from a shuffled copy | 4 / 5, 0 | 23 / 25, 0 | 11 / 12, 0 |
| Poisson rule | 27 / 37, 0 | 37 / 41, 0 | 24 / 32, 0 |
| Our test | 10 / 21, 1 | 26 / 30, 0 | 11 / 23, 1 |
| OSLOM started from the groups | 7 / 14, 1 | 11 / 15, 2 | 8 / 14, 0 |
| OSLOM alone | 9 / 18, 2 | 9 / 18, 2 | 9 / 18, 2 |

- **No rule is reliable here.** The artefact affects all of them.
- **A cut-off from a shuffled copy** lowers NOCD's errors to 4-5%, but retention drops to 57-58%.
- **Changing the cut-off does not help.** Values from 0.70 to 0.99 were tried after the verdict: at most 2 of 8 units pass.
- **OSLOM alone, without a GNN, has a lower mean error rate than the seed rule** in both versions. On Amazon and DBLP it matches about 3 to 36 times as many labelled communities as the detectors do. This is not a fair race: the detectors were limited to 50 communities and OSLOM was not.

## Original graphs (part B, descriptive)

Kept communities match labels better than removed ones of similar size in 7 of 8 units for NOCD, 8 of 8 for UCoDe and 7 of 8 for DSF-OCD. The F1 difference ranges from -0.06 to 0.58, and some units have very few pairs. **Agreement between seeds carries information, but not enough to be a rule.**

On Amazon it raises precision (NOCD 0.62 to 0.80) and lowers recall (0.54 to 0.39).

## What this means for the paper

- **The advice from stage 4 does not carry over.** On synthetic triangle graphs seed stability had 0-8% false communities; here it fails. That contrast is a result: a rule validated on synthetic graphs can fail near real structure.
- **What remains:** the audit (GNN detectors report communities where none exist), the comparison of rules, and now evidence that none of them is safe to use without care.
- **It cannot claim** a working filter, a better detector, or that OSLOM beats GNN detectors.

## Limits

- The twin-graph artefact above. A repaired design would need new graphs and a new frozen protocol, not a new analysis of these runs.
- Six of eight units are Facebook ego-networks. The two kinds of graph fail in opposite ways, so averages over units hide more than they show.
- No attributes were used, although UCoDe and DSF-OCD were designed for them.
- "In between" communities are outside the error rate, and may include real communities without labels.
- NOCD and DSF-OCD share a training objective.

Data: `results/stage5/runs.jsonl`, `summary.json`, `analysis.txt`; exploratory: `exploratory_large_groups.json` (`experiments/stage5/explore_large_groups.py`).
