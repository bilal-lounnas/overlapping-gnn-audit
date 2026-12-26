# Phase 3 results: datasets and calibration of the community test

2026-12-20. Protocol: [frozen before the results](04_calibration_protocol.md); file hashes were unchanged after the run. 7,273 graph replicates; none failed or was discarded. All graphs here are synthetic except in the last two sections. No GNN was used.

## Outcome

**The pre-specified rule found no calibration failure** in 15 confirmatory cells and 76 single-test checks. This supports the derivations in the tested settings; it does not prove them.

**Outside the assumptions the test is not safe.** It certifies sets in triangle-rich graphs without planted communities, and sets that overlap a real community the family has missed.

## 1. No communities (α = 0.05)

Share of graphs with at least one certified set. Six candidate sets per graph, several chosen by looking at the fitting edges.

| Graph | Graphs | Swap test (95% interval) | With BH | Binomial, estimated | Hypergeometric |
|---|---|---|---|---|---|
| Erdős-Rényi, N 500, degree 10 | 1,000 | 0.015 [0.008, 0.025] | 0.030 | 0.995 | 0.016 |
| Heavy-tailed, N 500, degree 5 | 1,000 | 0.007 [0.003, 0.014] | 0.016 | 0.713 | 1.000 |
| Heavy-tailed, N 500, degree 10 | 1,000 | 0.014 [0.008, 0.023] | 0.033 | 0.508 | 1.000 |
| Same, 5 times more samples | 300 | 0.023 [0.009, 0.047] | 0.050 | 0.557 | 1.000 |
| Heavy-tailed, N 500, degree 30 | 400 | 0.020 [0.009, 0.039] | 0.033 | 0.210 | 1.000 |
| Heavy-tailed, N 1,000, degree 10 | 500 | 0.008 [0.002, 0.020] | 0.034 | 0.900 | 1.000 |
| Heavy-tailed, N 5,000, degree 10 | 60 | 0.050 [0.010, 0.139] | 0.050 | 1.000 | 1.000 |

The N = 5,000 row has too few graphs to say more than "no evidence of failure". At α = 0.01, 0.10 and 0.20 the rates in this table's cells were at most 0.010, 0.050 and 0.067.

## 2. True and false candidates together (α = 0.05)

| Design | Graphs | FDR (95% interval) | Power | FDR with BH | Power with BH |
|---|---|---|---|---|---|
| 5 communities, degree 10 | 500 | 0.006 [0.003, 0.009] | 1.000 | 0.019 | 1.000 |
| 5 communities, degree 30 | 100 | 0.010 [0.002, 0.019] | 1.000 | 0.022 | 1.000 |
| Weak communities | 200 | 0.006 [0.001, 0.011] | 0.496 | 0.020 | 0.696 |
| Half the nodes in 4 communities | 150 | 0.005 [0.001, 0.009] | 1.000 | 0.015 | 1.000 |
| Nested | 300 | 0.008 [0.003, 0.014] | 0.978 | 0.018 | 0.991 |
| 50, 65 and 80% overlap | 200 | 0.001 [0.000, 0.002] | 0.969 | 0.007 | 0.986 |
| Sizes 15, 40, 100, 250 | 300 | 0.005 [0.002, 0.009] | 0.713 | 0.021 | 0.762 |
| Two complementary blocks | 300 | 0.000 [0.000, 0.000] | 1.000 | 0.000 | 1.000 |

- **The procedure is conservative**: FDR is about 0.01 or less against an allowed 0.05. Benjamini-Yekutieli is one reason. BH also stayed below 0.05 here, with more power on weak communities (0.70 against 0.50), but that remains an observation, not a guarantee.
- **Small communities are often missed.** Certified: 17% at 15 nodes, 68% at 40, 100% at 100 and 250.
- At 80% overlap, 84 to 99% of real communities were still certified.
- In the two-block design one block was dropped as non-identifiable in all 300 graphs and the other was certified in all 300. Testing both would have certified neither.
- The plug-in Binomial test certified false sets in most designs, partly because it ignores the other communities.

## 3. When the assumptions fail

| Setting | Graphs | Result |
|---|---|---|
| 10% of edges rewired to close triangles | 150 | Some set certified in 3.3% of graphs |
| 25% | 150 | **26.7%** |
| 50% | 150 | **84.7%** |
| A real community missing from the family | 200 | Mean share of certified sets with no effect of their own: **0.164** [0.150, 0.178] |
| Set sharing 20 / 40 / 60% of its nodes with the missing community | 200 | Certified in 0 / 8.5 / **74%** |
| Degree-randomised copies of 7 real graphs | 20 to 50 each | 0 to 4%; intervals reach up to 17% |

**Exploratory, added after seeing the results:** how triangle-rich are real graphs? Transitivity is the share of connected triples that are closed.

| Graphs | Transitivity |
|---|---|
| Stress graphs, 0 / 10 / 25 / 50% closure | 0.07 / 0.08 / 0.10 / 0.15 |
| Four MAG graphs | 0.18 to 0.30 |
| DBLP and Amazon subgraphs | 0.45 |
| Facebook ego-nets | 0.45 to 0.70 |

Every real dataset is more triangle-rich than our strongest stress graph. Real communities themselves create triangles, and the sizes and degrees differ, so these numbers do not say that certifications on real data are wrong. They do mean that **the error guarantee must not be claimed for real networks**, and that a certification there says only "denser than degrees and the other candidates explain".

## 4. Label communities of real graphs (descriptive)

Number certified out of the number tested, for three splits:

| Graph | Tested | Certified |
|---|---|---|
| Facebook 348 | 13 | 11, 12, 10 |
| Facebook 414 | 7 | 4, 5, 5 |
| Facebook 686 | 14 | 6, 7, 6 |
| Facebook 698 | 8 | 5, 5, 4 |
| Facebook 1684 | 15 | 14, 14, 14 |
| MAG Engineering | 16 | 16, 16, 16 |

Labels with fewer than 3 nodes were not tested. Uncertified labels are not shown to be false: many are small, and power is low there. The small graphs had more power than version 2 predicted: 4 to 5 of 8 labels were certified on Facebook 698. Results also change somewhat with the random split.

## 5. Limits of this evaluation

- Calibration graphs have at most 5,000 nodes; larger sizes are untested.
- The planted designs satisfy A2 exactly, which candidate sets from a GNN will not.
- Candidates came from Louvain, degrees and planted sets, not from a GNN.
- The proofs remain unreviewed.

## Reproduce

```
python -I data/download.py
python -I data/preprocess.py
python -m pytest tests
python experiments/calibration.py global      # also: planted, stress, labels
python experiments/analyse_calibration.py
```

Raw results: `results/calibration/*.jsonl`. Tables: `results/calibration/table_*.csv`.
