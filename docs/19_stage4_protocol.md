# Stage 4 protocol: which single communities can be trusted?

**FROZEN 2026-12-22.** Draft approved by the user the same day, including a run of up to 20 hours. Follows [version 5, section 4](02_phase2_proposal_v5.md). Changes from it are listed in section 2.

**Q4.** On graphs that mix planted communities with structureless parts, does our test reject false communities and keep real ones better than simpler rules, for each detector?

## 1. What could sink this

- **A simple rule may do as well.** The Poisson p-value on hidden edges (R3) uses the same data and the same correction as our test. A tie is quite possible, and then the test is no longer a main contribution (outcome C).
- **Most reported communities are neither real nor empty.** At effects 3 and 4, 35-70% are diluted versions of planted ones. The verdict does not count them, so they are always shown beside it.
- **"Empty" is not exactly the test's null hypothesis.** A large group with 5% extra edges may be rejected correctly by the test and still count as an error here.

## 2. Changes from version 5, found while drafting

A design check on 30 runs (spare graphs, two per effect and detector) counted the types of reported communities. **Neither our test nor any rival's verdict was computed.** Ranges over the two graphs:

| Effect | Planted communities found, of 6 (NOCD / DSF-OCD / UCoDe) | Empty among about 20 reported |
|---|---|---|
| 1.5 | 0 / 0 / 0 | 19 / 19 / 16-17 |
| 2 | 0-1 / 0-1 / 0-1 | 14-15 / 14 / 7-12 |
| 3 | 3 / 3-4 / 3-4 | 7-8 / 4-8 / 0 |
| 4 | 4-6 / 4-6 / 4 | 1-4 / 1-4 / 0 |
| 5 | 6 / 6 / 4-6 | 0-1 / 0 / 0 |

1. **Effects 2, 3 and 4 instead of 1.5, 2 and 3.** At 1.5 nothing planted is found, so no rule could recover anything.
2. **UCoDe reports empty communities only at effect 2.** Its error rate will rest on about a third of the graphs.
3. **R7 (OSLOM) does not score the groups it is given.** It rebuilt almost all of them, even with its extra runs switched off. It is therefore judged as a full alternative, on its own output.
4. **R8 (He et al.) uses the exact probability, not their bound.** Checked against simulation. On 1,000 graphs without communities it called every Louvain community significant, as expected, since it ignores that the detector searched for it. Kept as an example of that mistake.
5. **R9 (FOCS) is reported as "our variant" and cannot decide the outcome.** The literal reading ("member left in") matches the published equations and Algorithm 1, checked on the journal page. Still, at the 5% level it gives 5.7%, 7.9% and 6.6% false positives on three kinds of null graph (simple, with multiple edges, multiple edges erased), while the paper reports a conservative score. The difference is unexplained. The literal version is used.
6. **R10 (B-score) is left out.** It would need a new implementation from a paper not yet read in full. OSLOM, by the same group, partly covers it. The paper will state this gap.
7. **More computing time:** about 15-20 hours, not 9 (section 8).

## 3. Graphs

- 1,000 nodes, average degree 10, heavy-tailed degrees, independent edges given the model.
- Six planted communities: two each of 30, 60 and 100 nodes. Each one after the first takes 10% of its members from earlier ones. About 65% of nodes are in none.
- **Main set:** 100 graphs, effects 2, 3, 4 in turn (34, 33, 33).
- **Triangle set:** 50 graphs with triangle closure, reported separately, never in the verdict. The test's assumption fails there.
- **Tuning set:** 50 graphs without communities, used only to set cut-offs.
- Detectors: NOCD, UCoDe, DSF-OCD, with K = 20 and stage 3's settings. One verdict per detector.

## 4. Types of reported community

Only groups of 3 to 500 nodes are judged. The model is known, so expected edges are exact.

| Type | Definition |
|---|---|
| **Real** | F1 of at least 0.5 with a planted community |
| **Empty** | Not real, and expected internal edges at most 5% above what degrees alone give |
| **In between** | The rest. Counted and shown, not in the error rate |

## 5. Rules compared

| | Rule | Edges used | Cut-off | Detector runs |
|---|---|---|---|---|
| **T** | Our test, with the identifiability rule | 80% + 20% hidden | 5%, Benjamini-Yekutieli | 1 |
| R1 | Strength on fitting edges | 80% | Tuned | 1 |
| R2 | Strength on hidden edges | 80% + 20% | Tuned | 1 |
| R3 | Poisson p-value on hidden edges | 80% + 20% | As T | 1 |
| R4 | Held-out likelihood lost when the community is removed | 80% + 20% | Tuned | 1 |
| R5 | Best match in runs with other seeds | All | Tuned | 3 |
| R6 | Kojaku and Masuda's idea, 25 random copies (first 50 main graphs) | All | As T | 26 |
| R7 | OSLOM given the detector's groups | All | Its default | 1 |
| R8 | Exact configuration-model probability | All | As T | 1 |
| R9 | FOCS | All | As T | 1 |

- **Tuned cut-off:** the loosest value at which at most 5% of the tuning graphs have any accepted community. Set per detector, before the main graphs are analysed.
- **R6** is our own implementation, and using it on overlapping communities is our extension. It is first checked on 20 graphs without communities, because FOCS reports that the original is too permissive.
- T, R1-R4 judge communities found on 80% of the edges; R5, R6, R8, R9 judge those found on all edges, as a user would. The planted communities to recover are the same.

## 6. Measurements

1. **False discovery rate:** empty / (empty + real) among accepted communities, per graph (0 if none), then averaged.
2. **Recovery:** share of the six planted communities matched (F1 of at least 0.5) by an accepted community.
3. **AUC** for ranking real above empty, for all rules except R7.
4. Number of detector runs.

95% intervals by bootstrap over graphs; differences between rules are paired by graph. **Also always reported:** results per effect and community size, the share of "in between" accepted, the false discovery rate if those counted as false, and results with "empty" at 2% instead of 5%.

## 7. Decision rule, per detector

A rule is **acceptable** if the upper 95% limit of its false discovery rate is at most 10%. "Keeps up" means recovery at most 5 points below T. Comparisons with R6 use its 50 graphs. Checked in this order:

| Outcome | Condition | Consequence |
|---|---|---|
| **C. A simple rule is enough** | T is not acceptable, or an acceptable rule among R1-R5, R7, R8 keeps up | The test is no longer a main contribution |
| **B. Equal but cheaper** | T is acceptable and only R6 keeps up | The test is presented as the cheaper option |
| **A. The test wins** | T is acceptable, and every other acceptable rule recovers at least 5 points less, with a 95% interval of the difference above 0 | The test is a main contribution |
| **D. Unclear** | Anything else | Reported as such |

If the detectors disagree, each outcome is reported. The paper claims A only for detectors where it holds. If T recovers under 10% of planted communities, that is stated in the abstract, whatever the outcome.

**Expectation:** C is the most likely, through R3 or a tuned R2 or R4.

## 8. Running time

From stage 3's measured speeds, with 5 workers:

| Part | Hours |
|---|---|
| Main and triangle sets, all rules but R6 | 5.4 |
| R6 on 50 graphs | 5.7 |
| Tuning set | 1.7 |
| R6 check on 20 graphs | 2.3 |
| **Total** | **about 15** |

**Timed on 18 spare runs before freezing: about 18.6 hours**, under the approved 20.

## 9. Checks before freezing

1. Type definitions checked against simulated graphs.
2. T gives the same answer as in stage 3 on the same input.
3. R3, R4 and R6 tested on small cases with known answers.
4. The FOCS difference explained, or R9 demoted (section 2).
5. All rules see the same graph and split (stored hashes).
6. A planned stop and restart gives identical results.

**State on 2026-12-22:** checks 1, 2, 3, 5 and 6 pass (`tests/test_stage4.py`, 8 tests). Check 4: R9 demoted. Check 5 is repeated on the full results by the analysis.

## 10. Limits

- Synthetic graphs of one size and density; planted groups of 30-100 nodes.
- The model that generates the graphs satisfies the test's assumption. This favours T; the triangle set shows the other side.
- Real networks have triangles, so a good result here does not make certification reliable on them.
- R6 and R9 are our implementations, not the authors' code.

## 11. Order of work after approval

1. Code and checks (section 9). 2. Timing on spare graphs. 3. Freeze. 4. Tuning set and R6 check. 5. Main run. 6. Analysis, once. 7. Decision with you.

Code so far: `experiments/stage4/rules.py` (R8, R9), `check_rules.py` and `design_check.py`.

## 12. Details fixed before freezing

- **T:** communities failing the identifiability rule (0.10) are not certified and rank last in the AUC. All chains are run.
- **R3:** the Poisson mean comes from the hidden degrees. Correction over all judged communities; no identifiability rule.
- **R4:** the full model is refitted on the 80% without the community, starting from the full solution.
- **R5:** mean over the two other runs of the best F1.
- **R6:** quality is the community's share of modularity, size is its total degree; Gaussian kernel density with Scott's rule over the communities found on 25 degree-preserving copies.
- **R7:** starts from the supplied groups only (`-hint -r 0 -hr 0 -singlet`); its modules of 3 to 500 nodes count as accepted.
- **Tuned cut-off:** at most 2 of the 50 tuning graphs lie above it.
- **Triangle set:** a quarter of the edges is replaced by triangle-closing ones. Expected edges refer to the graph before closure.
- **Intervals:** 10,000 bootstrap samples of graphs within each effect. "Upper 95% limit" is the upper end of the two-sided 95% interval.
- **If R6 is too permissive on the 20 graphs without communities,** it is kept as it is and the rate is reported. The decision rule does not change.
