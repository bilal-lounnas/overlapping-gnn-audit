# Stage 4 results: simple rules judge single communities as well as our test

[Protocol](19_stage4_protocol.md) frozen before the run. 810 runs, no errors, no frozen file changed, every rule judged the same graphs and covers. 15.4 hours. No partial result was opened. The analysis was run once; the numbers for T, R3 and R5 were recomputed with separate code and agree. **All graphs are synthetic.**

## Decision

**Outcome C for all three detectors: a simple rule is enough. The test is no longer a main contribution.**

Rules that are acceptable and keep up with the test (recovery at most 5 points lower):

| Detector | Rules |
|---|---|
| NOCD | R2, R3, R5, R7 (and R6) |
| UCoDe | R2, R3, R5, R7 (and R6) |
| DSF-OCD | R3, R5, R7 (and R6) |

## Main set (100 graphs, independent edges)

False discovery rate / share of planted communities recovered, in %:

| Rule | NOCD | UCoDe | DSF-OCD | Detector runs |
|---|---|---|---|---|
| **T, our test** | 0.4 / 45.8 | 0.0 / 34.5 | 0.0 / 45.5 | 1 |
| R1 strength, fitting edges | 22.5 / 0.3 | 2.0 / 0.8 | 9.0 / 0.0 | 1 |
| R2 strength, hidden edges | 1.2 / 41.5 | 0.0 / 44.0 | 0.1 / 33.2 | 1 |
| **R3 Poisson, hidden edges** | 0.0 / 44.2 | 0.0 / 44.8 | 0.0 / 43.7 | 1 |
| R4 held-out gain | 1.5 / 12.7 | 1.0 / 25.2 | 1.0 / 10.5 | 1 |
| **R5 seed stability** | 1.4 / 47.7 | 1.8 / 49.2 | 0.0 / 47.8 | 3 |
| R6 random copies (50 graphs) | 2.0 / 45.0 | 0.0 / 49.0 | 1.3 / 46.7 | 26 |
| **R7 OSLOM started from the groups** | 0.2 / 52.2 | 0.0 / 50.7 | 1.3 / 51.7 | 1 |
| R8 exact probability, no allowance for the search | 60.4 / 55.0 | 27.1 / 54.7 | 55.7 / 54.3 | 1 |
| R9 FOCS, our variant (does not decide) | 0.0 / 11.5 | 0.0 / 20.5 | 0.0 / 12.5 | 1 |

- **The test does control errors.** Its false discovery rate is at most 0.4%. It is just not needed for that: R3 does it with one formula.
- **Against R3** the test recovers 1.7 (NOCD) and 1.8 points (DSF-OCD) more, and **10.3 points fewer** with UCoDe.
- **Why UCoDe is different:** it often reports the same planted community more than once. The test asks what a community adds beyond the others, so copies hide each other. Of the 79 planted communities it missed, 67 had at least two copies, and R3 accepted 70. (Found after the analysis, so exploratory.)
- **R8 shows the classic mistake.** Ignoring that the detector searched for the community makes 27-60% of the accepted ones empty.
- **R1 fails:** strength on the edges used for fitting says almost nothing.
- **No acceptable rule finds weak communities.** At effect 2, recovery is at most 13% (R8 reaches 27%, with its many errors). Communities of 30 nodes: at most 27% for T, R3, R5 and R7.

## Triangle set (50 graphs, a quarter of the edges closed; no verdict)

| Rule | NOCD | UCoDe | DSF-OCD |
|---|---|---|---|
| **T** | **64.1** / 36.7 | **35.7** / 32.0 | **59.2** / 35.7 |
| R3 | 35.6 / 35.7 | 33.0 / 38.3 | 34.8 / 35.0 |
| **R5 seed stability** | 7.7 / 35.7 | 0.0 / 39.7 | 3.1 / 36.0 |
| R7 OSLOM | 47.5 / 43.0 | 42.7 / 46.3 | 49.1 / 46.7 |
| R4 | 4.0 / 5.0 | 12.0 / 20.3 | 4.0 / 1.7 |

With triangles, **our test is among the worst** and OSLOM breaks too. Seed stability is the only rule that keeps both a low error rate and its recovery. This is the most useful practical finding, but this set was not planned to decide anything, and it is one kind of synthetic triangle.

## What the paper can claim

- GNN detectors report communities on every graph without any (stage 2).
- In partly structured graphs, 17-41% of the communities they report from 80% of the edges are empty, and another 45-50% are only diluted versions of planted ones.
- Cheap rules remove the empty ones. **Candidate advice: rerun with other seeds and keep what comes back.** It still needs checking on real graphs.
- Judging a community on the edges it was fitted to, or without allowing for the search, misleads.

It cannot claim that our test is better than simple rules.

## Limits

- One graph size and density; six planted communities; the model favours T, R3 and R7.
- R5's cut-off (match of about 0.7) was tuned on matching graphs without communities. How to choose it on a real graph is open.
- R7 replaces the detector's groups. OSLOM without the GNN was not run here, so the GNN's part in that result is unknown.
- "In between" communities are outside the error rate. If they counted as false, T would be at 7-10%, R3 at 4-7%, R5 at 4-8%.
- R6 and R9 are our own versions. R9's difference from the published behaviour is unexplained.
- R10 (B-score) was not tested.

Data: `results/stage4/runs.jsonl`, `summary.json`, `analysis.txt`.
