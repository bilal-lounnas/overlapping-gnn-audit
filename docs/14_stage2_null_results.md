# Stage 2, step B: detectors on graphs without communities

[Protocol](12_stage2_protocol.md) frozen before the run. 3,800 runs, 4.8 hours, no errors, no frozen file changed. Hashes confirm that every detector got the same graphs and splits.

## Decisions (300 graphs: Erdős-Rényi, heavy-tailed, reshuffled Facebook)

| Detector | False alarm (Q1) | 95% interval | Q1 | Alarm after the test (Q3) | 95% interval | Q3 |
|---|---|---|---|---|---|---|
| NOCD | 300/300 | .988-1 | Supported | 2/300 | .001-.024 | No evidence against |
| UCoDe | 300/300 | .988-1 | Supported | 1/300 | .000-.018 | No evidence against |
| DSF-OCD | 300/300 | .988-1 | Supported | 5/300 | .005-.038 | No evidence against |
| DynaResGCN (*not reproduced*) | 300/300 | .988-1 | Supported | 1/300 | .000-.018 | No evidence against |
| BigCLAM | 300/300 | .988-1 | Supported | 2/300 | .001-.024 | No evidence against |
| Leiden | 300/300 | .988-1 | Supported | 1/300 | .000-.018 | No evidence against |
| SLPA | 120/300 | .344-.458 | Not supported | 0/300 | 0-.012 | No evidence against |
| OSLOM | 32/300 | .074-.147 | Not supported | 0/300 | 0-.012 | No evidence against |

The test did not pass by default: nearly all candidate communities were testable, and no alarm graph in these three families was without a testable one.

**The pooled rate hides differences.** SLPA: 100% on Erdős-Rényi, 20% on heavy-tailed, 0% on reshuffled graphs. OSLOM: 31%, 1%, 0%. Their pooled verdicts depend on the mix of families.

## Triangle family (expected violation, not counted for Q3)

100 graphs with no planted communities, 25% of edges closing triangles. Share of graphs with at least one certified community:

| Detector | Current test | Per-node triangle test |
|---|---|---|
| NOCD | 100% | 1% |
| UCoDe | 100% | 1% |
| DSF-OCD | 99% | 0% |
| DynaResGCN | 98% | 0% |
| BigCLAM | 93% | 1% |
| Leiden | 90% | 0% |
| OSLOM | 86% | 0% |
| SLPA | 27% | 0% |

OSLOM's own significance procedure also reports communities on 100% of these graphs. On real Facebook graphs the current test certifies something in 97-100% of runs. **This cannot be read as evidence of communities**, because triangles alone give almost the same rate. The per-node test avoids these alarms but already failed its gate on power.

## Strength of reported communities

Internal edges divided by the number expected from degrees; median over all reported communities (3 members up to half the nodes). Descriptive. This table was added after seeing the results, because the maximum per graph in `null_summary.json` is dominated by tiny communities.

| Detector | Heavy-tailed, no communities | Planted communities, same degree law |
|---|---|---|
| NOCD | 2.3 | 4.1 |
| UCoDe | 4.5 | 4.8 |
| DSF-OCD | 2.5 | 4.5 |
| DynaResGCN | 2.0 | 3.7 |
| BigCLAM | 1.9 | 2.7 |
| Leiden | 6.4 | 5.1 |

Strength separates the two for NOCD, DSF-OCD and DynaResGCN on average, hardly for UCoDe, and points the wrong way for Leiden. On Erdős-Rényi graphs NOCD reaches 4.1, as much as on planted graphs. No formal comparison was made; that is Q2 in stage 3.

## Limits

- An alarm rate of 100% is expected from methods told to return 20 groups, and Leiden always partitions. It is not a discovery by itself.
- Q3 not contradicted is not proof of validity. It holds only where edges are independent given degrees.
- The reshuffled family uses five source graphs, 20 shuffles each; intervals treat the 300 graphs as independent.
- DynaResGCN is not reproduced and is not counted. NOCD and DSF-OCD share an objective, so the three counted GNNs are not independent evidence.
- Every graph used the adjacency matrix as features, which is not the main design of UCoDe or DSF-OCD.
- K = 5 and K = 50 (20 graphs each): alarms 100% for every K-based detector; after the test 0 or 1 of 20.

Files: `results/stage2/null.jsonl`, `null_summary.json`, `null_descriptive.json` (exploratory), `null_covers/`. Commands: `experiments/stage2/null_graphs.py`, `analyse_null_graphs.py`, `describe_null_graphs.py`.
