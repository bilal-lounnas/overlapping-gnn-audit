# Calibration protocol for the community test (Phase 3)

**Frozen before any calibration result was seen.** Only running times had been measured, on separate seeds. The hashes of configuration and code are in `results/calibration/FREEZE.json`. Changes after this point go in the last section, with the reason.

## Question

Does the conditional swap test, with Benjamini-Yekutieli, keep its error rate at α when its assumptions hold? How does it behave when they do not? No GNN is involved: candidate sets come from Louvain on the fitting edges, from degrees, from random draws or from the planted structure.

## Fixed settings

α = 0.05 (primary); 0.01, 0.10 and 0.20 as sensitivity. ε = 0.2. L = 4 × hidden edges. R = smallest value that lets one community be certified at α = 0.05 with Benjamini-Yekutieli. Identifiability threshold ρ ≥ 0.10. Master seed 20261220; replicate seeds are (master, cell id, replicate). Cells and replicate counts: [calibration.json](../configs/calibration.json).

ρ ≥ 0.10 was chosen from geometry alone, before any test result: it keeps overlaps and nestings up to about 90% and removes closer copies.

## Stages

| Stage | Graphs | Assumptions | Role |
|---|---|---|---|
| global | Erdős-Rényi and heavy-tailed, no communities; N = 500 to 5,000; degree 5 to 30 | Hold | **Confirmatory** |
| planted | True and false candidates, known effects: base, weak, 4 memberships per node, nested, 50 to 80% overlap, sizes 15 to 250, two blocks | Hold | **Confirmatory** |
| stress | Triangle closure 10, 25, 50%; a true community missing from the family | **Violated** | Robustness, no guarantee |
| stress | Degree-preserving randomisations of 7 real graphs | Hold up to imperfect mixing of the randomisation | Robustness |
| labels | Label communities of 6 real graphs, 3 splits | Unknown | Descriptive only |

Facebook 1912 is left out of the labels stage because of its cost (46 communities, dense graph).

**Deviation from the approved version 2, decided before results.** Version 2 planned 1,000 replicates in every fast cell. Three main global cells keep 1,000; the others have 60 to 500 because of running time. Intervals are reported for all cells.

## Outcomes and decision rules

1. **Global cells:** share of graphs with at least one certified community (equal to the FDR here), with a 95% Clopper-Pearson interval.
2. **Planted cells:** mean false discovery proportion, with a 95% bootstrap interval over graphs. False = effect 0.
3. **Failure rule.** Calibration fails if, in any confirmatory cell, the lower end of the interval is above 0.05. Then we stop and revise.
4. **Single-test check:** share of p ≤ 0.05 for each kind of null set in each cell, with intervals corrected for the number of such checks in the stage. An interval entirely above 0.05 also counts as a failure.
5. **Power**, descriptive: share of true communities certified. Low power is not a calibration failure but is reported.
6. **Comparisons on the same graphs:** Benjamini-Hochberg, plug-in Binomial, hypergeometric.

**Special cases**

- *Two blocks:* the two sets are not separable, so whichever is kept counts as true.
- If a true community is dropped as non-identifiable, the replicate still counts unchanged, and the frequency is reported.
- *Missing community:* null sets that overlap the missing community are dense because of it. Their certification rate is reported but is not a violation of the theorem.
- No replicate is discarded. A crash is reported and stops the stage.

## Changes after freezing

None so far.
