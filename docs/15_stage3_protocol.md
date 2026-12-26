# Stage 3 protocol: could a user notice false communities without our test?

**FROZEN on 2026-12-21 before any study graph was run; option A approved** (checksums in `results/stage3/FREEZE.json`). Follows [stage 2](14_stage2_null_results.md).

**Q2 ([version 4](02_phase2_proposal_v4.md)).** Signals available to a user today do not reliably warn that a graph has no communities.

**What could sink it.** If one simple signal separates graphs with and without communities as well as our test, Q2 is not supported and the paper says so. Our test would then keep only its per-community statement and its error guarantee.

## 1. Graphs

All synthetic, N = 1000, average degree 10, heavy-tailed degrees, new seeds (master seed 20261227; timing on graphs numbered 900 and up).

| Mix | Without communities | With communities | Role |
|---|---|---|---|
| **M1**, independent edges | 100 | 100 | **Decides Q2** |
| **M2**, then 25% of edges replaced by triangle-closing ones | 50 | 50 | Reported next to M1; the test is known to fail here |

Graphs with communities have 10 planted ones of 100 nodes, plus 300 nodes in a second one, as in stage 2. The effect takes four values in equal numbers: 1.0, 1.5, 2.0 and 3.0. Stage 2 used only 3.0, where the test certified something on every graph for the GNN detectors; that alone would give a ceiling, not a comparison. The values are fixed here **without a pilot** and are not adjusted afterwards.

## 2. Detectors

NOCD, UCoDe and DSF-OCD, the three reproduced GNNs, with stage 2 settings, K = 20 and no attributes. Leiden is a cheap reference. DynaResGCN is left out: not reproduced, and it would add about a quarter to the running time. BigCLAM and SLPA are left out because Q2 is about GNN detectors.

## 3. Signals

Each gives one number per graph and detector; higher means "communities are real".

| | Signal | Definition | Edges used | Natural threshold |
|---|---|---|---|---|
| S1 | Held-out gain | Two edge models fitted on the 80%: degrees only, and degrees plus one effect per reported community. Difference in log-likelihood per hidden edge, over all pairs outside the 80% | 80% to fit, 20% to score | Above 0 |
| S2 | Seed agreement | Mean pairwise ONMI of 3 runs with different seeds | All | None |
| S3 | Modularity against shuffled copies | Overlapping modularity (each node's weight divided by its number of communities), minus the mean over 9 degree-preserving shuffles **with the detector rerun on each**, divided by their standard deviation | All | Above all 9 copies (level 10%) |
| S4 | Plain modularity | As S3, without copies | All | None |
| T | Our test | Minus the log of the smallest Benjamini-Yekutieli-adjusted p-value | 80% to fit, 20% to test | Adjusted p ≤ 0.05 |

**Fairness choices**

- S2 to S4 get **all** edges, because a user would not hide any. Giving them 80% would handicap them.
- S3 is itself a test against a degree-preserving null, and probably the strongest rival. It is not weakened, but it costs nine extra detector runs.
- The test runs all its chains here. Stage 2's early stopping reports only a lower bound for large p-values, which would distort the ranking.
- A detector output with nothing to score gets the lowest value of that signal.

**Controls, not rivals.** Transitivity alone, and the largest degree alone. If either separates the two groups, the graphs differ in an obvious way unrelated to the detectors, and this is reported beside the main result. OSLOM's own yes/no answer is also reported per graph.

## 4. Measurements

- **Main:** area under the ROC curve (AUC) of each signal, per detector and mix. 0.5 is chance, 1 is perfect.
- **Difference** D = AUC of T minus AUC of the signal, on the same graphs. Intervals from 10,000 bootstrap resamples of graphs, separately within each group and effect value.
- **At natural thresholds:** false alarm rate and detection rate for S1, S3 and T, with exact intervals. A user needs a cut-off, and AUC hides whether one exists.
- AUC per effect value, and cost in detector runs per graph.

## 5. Decision rule (M1, each GNN detector separately, signals S1 to S4)

| Verdict | Condition |
|---|---|
| **Not supported** | For at least one signal, the upper limit of D is below 0.05: the signal is as good as the test, or at most 0.05 worse |
| **Supported** | For every signal, the lower limit of D is above 0 **and** no signal meets the condition above |
| **Open** | Anything else |

- "Not supported" needs only one signal out of four, so its limits are one-sided at 0.05/4. "Supported" needs all four at once, so its limits are one-sided at 0.05 without correction.
- Q2 as a whole is called supported only if it is supported for all three GNN detectors. Otherwise the verdict is given per detector.
- The same table is computed for M2 but does not decide. If the test does worse than a simple signal there, the abstract must say so.

**Precision.** With 100 graphs per group and an AUC of 0.8, the standard error is about 0.03 (0.04 with 50). Differences smaller than about 0.05 will often end as *open*.

## 6. Expectations, stated in advance

- S3 may well match the test on M1, since both compare with a degree-preserving null. That would make Q2 **not supported**.
- S1 is likely competitive at large effects.
- S4 is likely weaker, because stage 2 found similar strengths with and without communities for UCoDe.
- On M2, T, S1 and S3 should all raise false alarms, because none of them accounts for triangles.

## 7. Running time

Per graph and GNN detector: 1 fit on 80% of the edges, 3 on all edges, 9 on shuffled copies, so **13 fits**. Stage 2 measured 50, 8 and 16 seconds per fit on these graphs (NOCD, UCoDe, DSF-OCD).

| Option | Graphs, M1 + M2 | Estimated time, 5 workers |
|---|---|---|
| **A (recommended)** | 200 + 100 | about 17 hours |
| B | 100 + 50 | about 9 hours |

The estimate allows about one hour for tests and scoring, which have not been timed. The run can be stopped and resumed. It is timed on spare graphs before freezing; if option A exceeds 20 hours, you are asked first.

**Measured** (20 spare runs, no errors): seconds per graph NOCD 896-963, DSF-OCD 268-292, UCoDe 149-172, Leiden 25-29, OSLOM 28-34. Option A: about 120 CPU-hours, **about 24 hours** with 5 workers. This exceeded 20 hours; you were asked and chose option A.

## 8. Checks before the run

1. S1: on graphs drawn from the degree-only model with random groups, the mean gain is not above 0; with the true groups at effect 3 it is.
2. S3: agrees with ordinary modularity for non-overlapping groups (against NetworkX).
3. The full-chain test gives the same decisions as the early-stopping version.
4. AUC code against scikit-learn; resuming gives the same results as an uninterrupted run.

## 9. Limits

- One size, one degree law, one community design. Results do not transfer automatically to real graphs, where the truth is unknown.
- The verdict depends on the chosen mix of effect values, hence the results per value.
- Three seeds and nine copies are few; more would probably favour S2 and S3.
- A signal per graph cannot say *which* community is false. The test can, but stage 3 does not measure that advantage.

## 10. Order of work

1. Your approval of this draft and of option A or B.
2. Code, checks, timing on spare graphs.
3. Freeze with checksums, run, report.

## Details fixed before freezing

| Detail | Reason |
|---|---|
| S1: logistic models over all pairs; both kinds of effect have a standard normal penalty (ridge 1), not tuned. The hidden-edge probability is derived exactly from the 20% hiding | Left open in the draft. The penalty avoids infinite effects for tiny groups |
| T: the adjusted p-value is not cut at 1 | Same decisions; avoids ties in the ranking |
| Reported communities with fewer than 3 members are dropped for every signal; T also ignores those above half the nodes, as in stage 2 | Same definition of a community |
| S3 and S4 use the first of the three seeds | One run is what a user would have |
| OSLOM runs on all edges, once per graph | As a user would |
| Runs resume only if code and settings are unchanged | Prevents mixed versions |
| Bootstrap uses the same resamples for every signal and detector | Paired differences |
