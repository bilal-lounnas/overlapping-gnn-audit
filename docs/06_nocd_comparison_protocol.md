# Protocol: does the community test help NOCD?

**Frozen before any comparison result was seen.** Seen beforehand: running times, and NOCD's own scores with all edges and the true K (reproduction check below). Hashes: `results/nocd_comparison/FREEZE.json`. Later changes go in the last section.

## NOCD implementation

Authors' code, unmodified, run through an adapter for CPU and current PyTorch. Training settings of the paper: loss checked every 50 epochs, patience 10 checks, at most 5,000 epochs, cut-off 0.5. Facebook and synthetic graphs use structure only; MAG graphs use attributes.

Reproduction, ONMI in %, true K, all edges (10 seeds on Facebook, 3 on MAG):

| Graph | Structure: ours / paper | Attributes: ours / paper |
|---|---|---|
| Facebook 348 | 33.9 / 34.7 | 36.3 / 36.4 |
| Facebook 414 | 57.6 / 56.3 | 56.8 / 59.8 |
| Facebook 686 | 19.1 / 20.6 | 18.3 / 21.0 |
| Facebook 698 | 52.5 / 49.3 | 40.8 / 41.7 |
| Facebook 1684 | 36.4 / 34.7 | **33.1 / 26.1** |
| Facebook 1912 | 39.7 / 36.8 | **42.9 / 35.6** |
| MAG Computer Science | 33.7 / 34.2 | **45.6 / 50.2** |
| MAG Engineering | 19.7 / 18.4 | 37.0 / 39.1 |

Differences above 3.5 points are in bold and unexplained. The paper used an older TensorFlow version.

## Arms

K_max = 50 (20 on graphs under 200 nodes). B = 80% of the edges, the same for every arm of a run.

| Arm | Edges | Description |
|---|---|---|
| 1 | All | NOCD, K_max |
| 1h | All | NOCD, K chosen by held-out likelihood, refitted on all edges. **The practical competitor** |
| 2 | B | NOCD, K_max |
| 2h | B | NOCD, K chosen by held-out likelihood on the hidden edges, from {5, 10, 20, 50} |
| 2i | B | Arm 2 after the identifiability rule, **no test** |
| **3** | B | Arm 2i after the test (α = 0.05, Benjamini-Yekutieli) |
| 2r | B | Arm 2i, randomly reduced to as many communities as arm 3 (mean of 50 draws) |
| 2l | B | Arm 2i, reduced to as many communities as arm 3 by highest lift |
| 7 | B, then all | Arm 3, surviving columns trained further on all edges. No guarantee |
| o1, o2, o2i, o2r, o3 | | Same with the true K. Oracle, reported separately |

Arm 2r shows whether the test picks the *right* communities or only fewer. Arm 2i shows how much comes from removing near-duplicates.

## Primary contrasts (ONMI, K unknown, 8 real graphs)

| | Contrast | Question |
|---|---|---|
| P1 | 3 − 2i | Does the test itself help? |
| P2 | 3 − 2 | Does our whole filter help? |
| P3 | 3 − 2h | Is it better than choosing K by held-out likelihood? |
| P4 | 7 − 1h | Is it worth using in practice? |

**Decision rule, per contrast.** Average over seeds within each graph. *Supported* if the difference is positive on at least 7 of 8 graphs (one-sided sign test p = 0.035). *Harmful* if negative on at least 7 of 8. Otherwise *inconclusive*. Two-sided Wilcoxon p-values with Holm correction over the four contrasts are also given. Six of the eight graphs are ego-nets of the same kind, so this is weak evidence about other networks in either case.

Omega is the second primary metric, reported with the same rule. Other contrasts are secondary.

**Consequence.** If P1 and P2 are not supported, the case for a new decoder built around this test is weak, and we discuss the direction before building anything.

## Other measurements

- **No communities:** 20 degree-randomised copies of five ego-nets and 20 heavy-tailed random graphs. Share of graphs where NOCD reports communities, before and after the test. Family-wise error should be at most 0.05 after the test.
- **Planted graphs (synthetic):** 10 overlapping communities, degrees 10 and 30, 10 graphs each. Also the share of reported communities whose best Jaccard with a planted one is below 0.5. This is a mismatch rate, not FDR.

## Conventions

- Empty output scores 0 and is counted.
- Candidates with fewer than 3 nodes are not tested and count as not certified.
- Label communities without members are removed (one, on Facebook 698). The reproduction check kept the paper's K = 13 there.
- Seeds: 0 to 9 on ego-nets; 0 to 4 on MAG Engineering; 0 to 2 on MAG Computer Science. **Version 3 planned 10 everywhere; reduced on MAG because of running time, decided before results.** Splits use 1000 + seed.
- The test stops early for a community once it can no longer be certified. This cannot change any decision; checked against the full test.
- The authors' edge sampler uses the same batches for every seed. Seeds therefore change initialisation, dropout and the split, not the batches.

## Changes after freezing

None so far.
