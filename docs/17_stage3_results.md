# Stage 3 results: simple signals warn a user about as well as our test

[Protocol](15_stage3_protocol.md) frozen before the run. 1,500 runs on 300 synthetic graphs, no errors, no frozen file changed, same graphs for every detector. The run was paused at 896 runs and resumed the same day; no partial result was opened.

## Decision

**Q2 is not supported.** We cannot claim that signals available today fail to warn about missing communities.

| Detector | Verdict (M1) | Why |
|---|---|---|
| NOCD | **Open** | The test beats three signals, but not held-out gain (difference +0.005, limits −0.049 to +0.079) |
| UCoDe | **Not supported** | Seed agreement is as good (−0.043, upper limit +0.023) |
| DSF-OCD | **Not supported** | Held-out gain is as good (−0.041, upper limit +0.025) |

Leiden, reference only: modularity against shuffled copies is *better* than the test (−0.093, upper limit −0.021).

## How well each signal separates the graphs (AUC, 0.5 is chance)

**M1, independent edges, 100 + 100 graphs (decides)**

| Signal | NOCD | UCoDe | DSF-OCD | Leiden |
|---|---|---|---|---|
| Our test | .836 | .819 | .811 | .780 |
| Held-out gain | .831 | .791 | .853 | .804 |
| Seed agreement | .765 | .863 | .799 | .761 |
| Modularity against shuffled copies | .745 | .670 | .746 | .873 |
| Plain modularity | .731 | .662 | .766 | .864 |

**M2, 25% triangle closure, 50 + 50 graphs (does not decide)**

| Signal | NOCD | UCoDe | DSF-OCD | Leiden |
|---|---|---|---|---|
| Our test | .716 | .712 | .735 | .631 |
| Held-out gain | .787 | .701 | .793 | .763 |
| Seed agreement | .687 | .767 | .698 | .578 |
| Modularity against shuffled copies | .542 | .488 | .630 | .621 |
| Plain modularity | .541 | .405 | .615 | .713 |

**No single signal is best everywhere.** Held-out gain is the most even: within 0.03 of the test or better for every detector on both mixes.

**Effect size decides.** On M1, with effect 2 or more, the test and held-out gain have an AUC of at least .97. At effect 1 nothing works: all signals lie between .43 and .65.

## At a fixed threshold (M1: false alarms / detections, out of 100)

| Rule | NOCD | UCoDe | DSF-OCD | Leiden |
|---|---|---|---|---|
| Our test, 5% level | 1 / 48 | 3 / 51 | 0 / 46 | 1 / 47 |
| Held-out gain above 0 | 0 / 0 | 0 / 25 | 0 / 0 | 0 / 25 |
| Above all 9 shuffled copies, 10% level | 6 / 52 | 7 / 41 | 9 / 55 | 10 / 68 |

OSLOM alone, with its own significance rule: 1 / 54.

- Held-out gain **ranks** graphs well, but zero is a poor cut-off: for NOCD and DSF-OCD it never signals communities, not even at effect 3. A user would have to find another cut-off.
- Seed agreement has no natural cut-off at all.
- The test has a usable cut-off, but so does the comparison with shuffled copies, and OSLOM does as well as the test. The levels differ (5% and 10%), so detections are not directly comparable.

**With triangles (M2)** the test, the shuffled copies and OSLOM all raise false alarms on 98-100% of graphs. Held-out gain above 0 raises none, but detects only 0 to 8 of 50.

## Expectations stated in the protocol

| Expected | Observed |
|---|---|
| Shuffled copies may match the test on M1 | Only for Leiden; clearly weaker for the GNN detectors |
| Held-out gain competitive at large effects | Yes, and overall |
| Plain modularity weaker | Yes for GNNs, not for Leiden |
| Test, held-out gain and shuffled copies all raise false alarms on M2 | Test and shuffled copies yes; **held-out gain no** |

## What this means for the paper

- Remove any claim that users cannot notice false communities.
- State in the abstract that simple graph-level signals separate graphs with and without communities about as well as the test.
- What may remain: a stated error guarantee where edges are independent given degrees, and a verdict on **each community** instead of the whole graph. **Neither advantage was compared with a rival here.** The per-community one in particular is still an assumption.

## Limits

- One graph size, degree law and community design; verdicts depend on the mix of effects.
- "As good" means at most 0.05 worse in AUC, as fixed in advance. It does not mean equal.
- Transitivity alone reaches .68 on M1 and .69 on M2, and the largest degree .66 on M1: the graphs also differ in ways unrelated to detectors.
- Three seeds and nine copies; more might help those signals.
- Held-out gain is our own implementation, with an untuned penalty.

Files: `results/stage3/runs.jsonl`, `summary.json`. Commands: `experiments/stage3/warning_signs.py`, `analyse_warning_signs.py`.
