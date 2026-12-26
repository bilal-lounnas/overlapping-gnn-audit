# Results: does the community test help NOCD?

Run under the [frozen protocol](06_nocd_comparison_protocol.md): 208 runs, none failed, file hashes unchanged, no protocol change. The four primary ONMI contrasts were recomputed from the saved covers by a separate script and agree.

## Verdict

**The test is not shown to improve agreement with the labels.** None of the four primary contrasts is supported, for ONMI or Omega. Under the protocol's consequence rule, the case for a new decoder built around this test is weak.

| ONMI contrast | Graphs up / down (of 8) | Mean | Holm p | Verdict |
|---|---|---|---|---|
| P1: test − same candidates untested | 4 / 4 | −0.002 | 1.0 | Inconclusive |
| P2: whole filter − NOCD on 80% | 5 / 3 | +0.005 | 1.0 | Inconclusive |
| P3: test − K by held-out likelihood, 80% | 2 / 6 | −0.031 | 1.0 | Inconclusive |
| P4: test and refit − K by held-out likelihood, all edges | 3 / 5 | −0.037 | 1.0 | Inconclusive |

Omega gives 5/3, 5/3, 2/6 and 3/5, also inconclusive. The harm threshold (7 of 8 negative) was not reached either. With eight graphs, only large and consistent effects could have been detected.

### ONMI per graph

| Graph | NOCD, all edges (1) | K by held-out, all edges (1h) | K by held-out, 80% (2h) | Untested candidates (2i) | Test (3) | Test and refit (7) |
|---|---|---|---|---|---|---|
| Facebook 348 | .316 | .328 | .326 | .334 | .322 | .329 |
| Facebook 414 | .417 | .496 | .471 | .427 | .506 | .556 |
| Facebook 686 | .202 | .200 | .185 | .182 | .159 | .178 |
| Facebook 698 | .513 | .510 | .474 | .486 | **.330** | **.315** |
| Facebook 1684 | .315 | .321 | .312 | .311 | .342 | .345 |
| Facebook 1912 | .388 | .397 | .386 | .384 | .370 | .375 |
| MAG Computer Science | .350 | .505 | .485 | .372 | .402 | .414 |
| MAG Engineering | .246 | .359 | .351 | .268 | .314 | .306 |

The held-out grid {5, 10, 20, 50} contains 20, which is close to the true K of both MAG graphs (18 and 16), and 20 was chosen in all eight MAG runs. This may flatter arms 1h and 2h there.

## What the test does do (secondary results)

- **It removes false alarms on graphs without communities.** NOCD, with the authors' code, reported communities on 120 of 120 such graphs. After the test, 1 of 120 still had one. Each of the six graph types has only 20 graphs, so the per-type intervals reach 17 to 25%.
- **It does not remove at random.** It beat random removal of the same number of communities on 8 of 8 graphs (mean +0.076 ONMI), and removal by lowest lift on 8 of 8.
- **It trades recall for precision.** Against the same untested candidates, precision rose and recall fell on 8 of 8 graphs.
- **Synthetic graphs (planted, 10 communities).** Against untested candidates: +0.13 ONMI at degree 10 and +0.21 at degree 30. Against held-out K: no clear difference at degree 10 (−0.03, interval −0.15 to +0.10) and +0.21 at degree 30.
- **Hiding 20% of the edges was not the main cost for NOCD itself:** arm 2 minus arm 1 averaged −0.006 ONMI.

## Why it does not help (exploratory, done after seeing the results)

Script: `experiments/exploratory/why_rejected.py`.

**The test lacks power for small communities.** On the ego-nets, the share of candidates certified was:

| Candidate size | Certified | Mean best F1: certified / rejected |
|---|---|---|
| 3–9 | 26% | .70 / .40 |
| 10–19 | 61% | .61 / .44 |
| 20–39 | 64% | .59 / .46 |
| 40 and more | 92% | .67 / .57 |

Within every size class, certified candidates match the labels better. But many rejected ones are useful: on Facebook 698, 61% of them have a best F1 of at least 0.5.

**Even the true circles often fail.** We gave the label communities themselves to the test. It certified 22% (Facebook 698) to 81% (Facebook 1684) of them, and 29% of those with 3 to 9 members. A better decoder cannot fix this: the limit is in the hidden edges, the null model and the correction for multiple testing.

## Hypotheses

| | Status after this run |
|---|---|
| H1: GNN detectors report communities where there are none | Supported for NOCD |
| H3: testing improves ONMI and Omega when K is unknown | **Not supported on real graphs** |
| H4: the number of surviving communities estimates K better than held-out likelihood | Not supported: closer on 3 of 8 real graphs. Good on planted graphs (10.6 and 13.1 for 10) |
| H5: refitting recovers accuracy | Inconclusive: up on 6 of 8, mean +0.009 |

## Limits

- Six of the eight graphs are ego-nets of one kind. MAG has 3 and 5 seeds.
- Labels are incomplete: a community can be real and unlabelled, so a rejected or unmatched candidate is not necessarily false.
- "Certified" on real graphs carries no guarantee, because triangles violate the test's assumptions.
- NOCD is the only detector tested, and some attribute results differ from the paper by 5 to 7 points (protocol).

## Reproduce

```
python experiments/nocd_comparison.py synthetic     # also: null, real, mag
python experiments/analyse_nocd_comparison.py
python experiments/exploratory/why_rejected.py
```

All stages took 5.3 hours on five cores. Tables: `results/nocd_comparison/table_*.csv`.
