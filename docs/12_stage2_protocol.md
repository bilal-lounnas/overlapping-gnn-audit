# Stage 2 protocol: how often do detectors report communities that are not there?

**FROZEN on 2026-12-21, before any step B graph was run** (checksums in `results/stage2/FREEZE.json`). The downloads were approved and done on 2026-12-20; step A (reproduction) is done: [results](13_stage2_reproduction.md). Changes since the first draft are listed at the end.

Questions from [version 4](02_phase2_proposal_v4.md):

- **Q1.** Do overlapping GNN detectors report communities on graphs without any?
- **Q3.** Does the test keep false alarms at or below 5% where its assumptions hold?

## 1. Download list

Sizes and versions were read from GitHub, PyPI and oslom.org on 2026-12-20.

| # | What | Source, version | Size | Licence | Why |
|---|---|---|---|---|---|
| 1 | DynaResGCN, code files only | github.com/buet-gd/Deep-DynaResGCN-community, `51bfd6a` | about 0.1 MB (its data and notebooks, over 70 MB, are skipped) | MIT | GNN detector, authors' code |
| 2 | DSF-OCD, code, licence and raw results | github.com/SajidHossainKhan01/DSF-OCD, `6b6fd61` | about 1 MB | MIT | GNN detector, authors' code (2026). Also contains a port of UCoDe and a BigCLAM version |
| 3 | UCoDe, four code files | github.com/AU-DIS/UCoDe, `09f968b` | about 0.03 MB | **None stated** | Only to check the port in item 2 against the authors' code. Never redistributed by us |
| 4 | OSLOM 2 | oslom.org/code/OSLOM2.tar.gz | 0.9 MB | **Not stated on the site**; to be checked in the archive | Classical reference with its own significance test |
| 5 | scikit-learn 1.10.0, joblib, narwhals, threadpoolctl, tqdm | PyPI, into the project's `.venv` | about 10 MB | BSD, MIT, MPL | Needed by items 1 and 2 |
| 6 | ziglang 0.17.1 | PyPI, into the project's `.venv` | 102 MB | MIT | C++ compiler for OSLOM; this computer has none. Nothing is installed system-wide |

**Handling.**

- Each item goes into its own folder under `third_party/`. Version and SHA-256 are recorded.
- The code is read before it is run. Notebooks and pickled files are not opened.
- OSLOM comes over plain HTTP without a published checksum, so its origin cannot be verified. It is the riskiest item.
- Items 3 and 4 are excluded from anything we publish unless the authors allow it. I will not contact them; that would be for you to do.

**Not needed:** NOCD and all graphs are already here. Leiden is in NetworkX. SLPA is short and will be written from its paper, since the public version is GPL.

## 2. Detectors

| Detector | Type | Training objective | Code | Published Facebook scores available |
|---|---|---|---|---|
| NOCD | GCN | Bernoulli-Poisson | Authors | Yes, **already reproduced** |
| DynaResGCN | Deep residual GCN on a randomly enlarged graph | Bernoulli-Poisson | Authors | Yes |
| UCoDe | GCN | Modularity-based contrastive | Port checked against the authors' code | Yes |
| DSF-OCD | GCN with two input streams | Bernoulli-Poisson | Authors. Manuscript under review, not peer reviewed | Yes, per seed |
| BigCLAM | No neural network | Bernoulli-Poisson | Re-implementation in item 2 | Reference only |
| SLPA | Label propagation | None | Own implementation | Reference only |
| OSLOM | Statistical significance | Own null model | Authors | Reference only |
| Leiden | Partition | Modularity | NetworkX | Reference only |

**Limits of this selection**

- Three of the four GNN detectors share NOCD's objective. They are **not independent** evidence about GNNs in general.
- AOCD is left out: no authors' code was found, only a re-implementation.
- vGraph is left out: it is not a GNN in the usual sense, and its repository states no licence.
- No code was found for LQ-GCN, DISCO or DGOCD.

## 3. Step A: reproduction

Six Facebook graphs with labels, true number of communities, all edges, 10 seeds, each paper's own settings.

| Detector | Setting | Target (ONMI %, graphs 348, 414, 686, 698, 1684, 1912) |
|---|---|---|
| NOCD-G | Done earlier | 34.7, 56.3, 20.6, 49.3, 34.7, 36.8 |
| DynaResGCN-G | Layers and threshold from the paper's table, which differ per graph | 39.8, 58.0, 25.4, 51.0, 44.3, 40.1 |
| UCoDe | Attributes, 500 epochs, threshold 0.9 as in the code | 33.9, 59.5, 22.1, 34.9, 33.3, 33.1 |
| DSF-OCD | Default configuration, per-seed file of the authors | 38.3, 55.6, 18.1, 47.3, 36.9, 38.7 |

**A detector counts as reproduced** if its mean over the six graphs is at most 3 points below the target, and at least 4 of 6 graphs are within 5 points. NOCD-G meets this: mean +1.1, largest gap 3.2.

A detector that fails is reported as *not reproduced* and does not count towards the minimum. **If fewer than three GNN detectors are reproduced, the GNN claim is narrowed to those that are.** Settings are not tuned until the numbers match. Only differences from the published code or paper are corrected, and each is logged.

DynaResGCN's published settings vary from graph to graph. The paper varies the number of layers over {2, 3, 5, 7, 10, 15} and the threshold, and reports the best per dataset. It mentions no validation set, so the choice appears to use the same labels as the score. Its published scores are therefore optimistic. That matters less here: reproduction checks the code, and step B uses one fixed setting (3 layers, threshold 0.5, as in its `run-deep.py`). Step B has no labels, so it uses one fixed setting.

## 4. Step B: graphs without communities

100 graphs per family, new seeds, the same graphs for every detector.

| Family | Size | Test's assumption holds? |
|---|---|---|
| Erdős-Rényi | N = 1000, average degree 10 | Yes |
| Heavy-tailed degrees | N = 1000, average degree 10 | Yes |
| Real graphs with edges reshuffled, degrees kept (20 each from Facebook 348, 414, 686, 698, 1684) | N = 61 to 786 | Yes, up to the finite shuffle |
| Heavy-tailed, 25% of edges closing triangles | N = 1000, average degree 10 | **No** |

**For comparison:** 20 graphs with 10 planted overlapping communities (average degree 10), and the six real Facebook graphs with 5 seeds each.

**Settings.** One setting per detector everywhere, from its code's defaults. K = 20 for methods that need a number of communities, on every graph. On 20 heavy-tailed graphs K = 5 and K = 50 are also run. No graph has attributes, so detectors that need them receive the adjacency matrix instead, as NOCD-G does. This is **not** how UCoDe and DSF-OCD were mainly designed, and is reported as such.

**Splitting.** Every detector sees 80% of the edges; 20% are kept for the test. False alarms therefore refer to detectors trained on 80% of the edges.

## 5. Measurements

| Measure | Definition |
|---|---|
| **False alarm (Q1)** | At least one reported community with at least 3 members and at most half the nodes |
| Number of communities, coverage | Communities of size 3 or more; share of nodes in at least one |
| Strength | Internal edges divided by the number expected from degrees, on the detector's own 80% |
| **False alarm after the test (Q3)** | At least one community certified: 20% hidden, ρ ≥ 0.10, Benjamini-Yekutieli, α = 0.05 |
| Per-node triangle test | Triangle family only, reported as a cautious alternative with low power |

**Why Q1 alone is weak.** Methods told to return 20 groups will usually return groups. An alarm rate near 100% is expected for them and proves little by itself. The informative part is whether the reported communities *look* as convincing as those on planted and real graphs. Stage 2 describes this; stage 3 tests it formally. The paper must not present the alarm rate alone as a discovery.

## 6. Decision rules

| | Rule, for each detector separately |
|---|---|
| Q1 | **Supported** if the lower 95% limit of the alarm rate, over the 300 graphs of the first three families, is above 50%. **Not supported** if the upper limit is below 50%. Otherwise open |
| Q3 | **Contradicted** if the 95% interval of the alarm rate after the test, over the same 300 graphs, lies entirely above 5%. Otherwise *no evidence against it*, with the interval |

Intervals are exact binomial (Clopper-Pearson). Every family is also shown separately.

**Known in advance.** The triangle family is expected to violate the 5% level, since the test failed there before ([results](11_node_triangle_results.md)). It is included because real networks have triangles, and does not count for Q3.

Failed or non-converged runs are recorded and listed. They count as "no community reported" for Q1, which works against our hypothesis.

## 7. Running time

NOCD needs about 2 hours for the 400 graphs, estimated from 120 earlier runs. The other detectors have not been timed here. They are timed on other seeds before freezing. If the total exceeds about 8 hours, the number of graphs is reduced **before** freezing and you are told.

**Measured before freezing** (80 runs on graphs numbered 900 and up, no errors, `results/stage2/null_timing.jsonl`): seconds per run on a 1,000-node graph, fit plus test: NOCD 49-66, DynaResGCN 28-42, OSLOM 22-46, DSF-OCD 14-25, UCoDe 8-23, SLPA 5-11, BigCLAM 7-15, Leiden 1-10. All 3,800 runs: about 21 CPU-hours, about 4.3 hours with 5 workers. Below 8 hours, so no graphs are removed.

## 8. Order of work

1. Your approval of the download list.
2. Download, record checksums, read the code, check licences.
3. Adapt the detectors to the current software, with tests against the original formulas.
4. Step A, then a report to you, including any detector that failed.
5. Time step B, freeze this protocol, run it, report.

## Changes before freezing

| Change | Reason |
|---|---|
| OSLOM's licence: GPL-2.0 or later, stated in its sources | Found in the archive |
| Only `oslom_undir` is built; its `system()` calls are replaced by safe equivalents | The calls are Unix commands that would otherwise reach the Windows shell |
| **A community covering more than half the nodes does not count as an alarm** | OSLOM reports a random graph as one module holding every node, which means "no structure". Decided before any stage 2 graph was run |
| Leiden through NetworkX must be told to use modularity | Its default, the Constant Potts Model with resolution 1, returns single nodes |
| K for step A is the number of communities in the source file, empty ones included | As the authors and our NOCD reproduction do |
| **Step B details fixed before any step B graph was run** (config `configs/stage2_null.json`, runner `experiments/stage2/null_graphs.py`) | The draft left them open |
| Only reported communities that could be an alarm (3 members up to half the nodes) go to the test; Q3's alarm is one of them certified | Keeps Q1 and Q3 about the same communities |
| Graph, split and seeds come from one generator per graph (master seed 20261226), so every detector gets the same graph, split and seed | Checked by hashes stored with every run |
| NOCD uses the settings of its reproduced runs: at most 5000 epochs, checked every 50 | As in step A and the NOCD comparison |
| DynaResGCN: 3 layers, threshold 0.5; it runs but is marked *not reproduced* and does not count towards the GNN minimum | Missed the reproduction rule by 0.01 points; decided with you on 2026-12-21 |
| The K = 5 and K = 50 runs reuse the first 20 heavy-tailed graphs and splits, and only K-based detectors run on them | Only K changes |
| Real comparison graphs are used without attributes, like every step B graph; each graph gets 5 splits | Same input type for all graphs |
| The per-node triangle test runs on the triangle family only, rigid, chain length 64 per hidden edge, on the same communities and number of chains as the current test | Settings of its gate |
| Timing was measured on other seeds (graphs numbered 900 and up) | Section 7 |
