# Stage 5 protocol: does "rerun and keep what comes back" work on real graphs?

**FROZEN 2026-12-23.** Draft approved by the user the same day, including a run of up to 12 hours. Follows [stage 4](20_stage4_results.md), outcome C. Replaces the [older real-graph draft](16_stage4_protocol.md), which was about our test.

**The seed rule.** Run the detector three times on the same graph with different seeds. Keep a community if its best F1 with the communities of the other two runs averages above **0.70**.

**Q5.** On graphs with real structure, does the seed rule remove false communities and keep the ones that match labels, for each detector?

## 1. What could sink this

- **Real communities may be unstable too.** The rule would then remove too much.
- **Stable is not the same as true.** A detector can make the same mistake with every seed.
- **0.70 comes from synthetic graphs.** Stage 4 tuned it at 0.72, 0.70 and 0.68. It may not carry over.

## 2. Why labels alone are not enough

A feasibility check ran each detector once on real graphs. **The seed rule was not computed.** On real graphs, 50-100% of the reported communities already match a label, and an unmatched one is not necessarily false, because labels are incomplete. So labels cannot show whether *false* communities are removed.

**Twin graphs solve this.** Each real graph is joined to a shuffled copy of itself:

1. The copy has the same degrees, but its edges are shuffled, so it has no communities.
2. In a second version, a quarter of the copy's edges are replaced by triangle-closing ones. This is the harder case: it broke our test and OSLOM in stage 4.
3. Then 10% of the edges of each half are re-paired across the halves.

Half of the graph is then real, and half is known to be empty. In 21 trial runs, every one had both kinds: 2-34 real and 2-21 false communities.

## 3. Graphs (all on disk, no download)

| Unit | Graphs | State |
|---|---|---|
| Facebook 348, 414, 686, 698, 1684, 1912 | 6 real graphs, 5 random versions of each | Used in the NOCD comparison and stage 2; seed agreement never measured on them |
| Amazon | 10 samples of about 1,000 nodes | **Never given to a detector before this check** |
| DBLP | 10 samples of about 1,000 nodes | **Never given to a detector before this check** |

- Samples grow from labelled communities in the full networks, so labelled regions are over-represented. **The 20 samples share no node with each other or with the two spare samples per network used in the check** (900, 901).
- The two MAG graphs used earlier, and the two unused ones, are left out: their communities have hundreds to thousands of nodes and a run takes much longer.
- **There are 8 units:** each Facebook graph is one, and each group of 10 samples is one.
- Detectors: NOCD, UCoDe, DSF-OCD, on edges only. 50 communities requested (20 below 200 nodes). Other settings as in stage 4.

## 4. Three parts

| Part | Graphs | Purpose |
|---|---|---|
| **A. Twin graphs** | 50, in 2 versions | **Decides** |
| B. Original graphs | 50 (6 x 5 seed sets, 20 samples) | Descriptive: do kept communities match labels better than removed ones **of similar size** (within a factor of 1.25)? |
| C. Fully shuffled copies | 50 | Descriptive: how often does the rule keep anything where nothing exists? Does a cut-off taken from a shuffled copy work better than 0.70? |

**Types in part A.** *False*: at least 80% of members in the shuffled half. *Real*: not false, and F1 of at least 0.5 with a label. *In between*: the rest, counted and shown, not in the error rate. Only groups from 3 nodes to half the graph are judged.

## 5. Rules compared

| Rule | Edges used | Detector runs |
|---|---|---|
| No rule | All | 1 |
| **Seed rule, cut-off 0.70** | All | 3 |
| Poisson rule (R3 of stage 4) | 80% + 20% hidden | 1 |
| Our test | 80% + 20% hidden | 1 |
| OSLOM started from the detector's groups | All | 1 |
| **OSLOM alone** | All | 0 |

OSLOM alone closes a gap of stage 4: it shows whether the GNN adds anything to OSLOM's result.

## 6. Measurements in part A

1. **False discovery rate:** false / (false + real) among kept communities, per graph, then averaged per unit.
2. **Retention:** labelled communities matched after the rule, as a share of those matched without it.

Each of the three runs is judged once against the other two, and the three results are averaged. Also reported: the share of "in between" kept, precision, recall, ONMI and Omega before and after, results per community size, and what the rule costs in recall.

## 7. Decision rule, per detector

A unit **passes** if, in both versions of the twin graphs, the seed rule has a false discovery rate of at most 10% **and** a retention of at least 80%. A unit with fewer than 10 false or 10 matched communities in total, before any rule, is not evaluable.

| Verdict | Condition | Consequence |
|---|---|---|
| **Supported** | At least 7 of 8 units pass | The paper recommends the seed rule, with its limits |
| **Not supported** | At least 3 evaluable units fail | No recommendation; the paper reports why |
| **Open** | Anything else | Reported as such |

If only one of the two conditions fails, the paper says which. Comparisons with the other rules are descriptive: eight units are too few for strong claims. No unit, detector or cut-off is changed after the run.

**Expectation:** the error rate should pass, as in stage 4's triangle graphs (0-8%). **Retention is uncertain**, mainly for small communities and for UCoDe.

## 8. Changes from version 5

Version 5 planned stage 5 as descriptive after outcome C. **This draft adds one deciding part (A).** Reason: the seed rule would be the paper's only practical advice, and so far it has been tested on synthetic graphs only.

## 9. Running time

| Part | Hours (5 workers) |
|---|---|
| A | 5.2 |
| B | 1.3 |
| C | 0.9 |
| **Total** | **about 7.5** |

These were the draft's estimates. **Timed on 35 spare runs before freezing: about 5 hours**, under the approved 12.

## 10. Checks before freezing

1. Twin graphs: degrees kept, no double edges, and the shuffled half has no excess of internal edges for label-sized groups.
2. The seed rule, Poisson rule and test give the same results as stage 4's code on the same input.
3. The analysis runs on data with shuffled scores, including empty covers, before any verdict is seen.
4. All rules see the same graphs (stored hashes). A stop and restart gives identical results.

**State on 2026-12-23:** all four checks pass (`tests/test_stage5.py`, 5 tests). Label-shaped groups in the shuffled halves have 0.94 to 1.00 times the edges expected from degrees, against 2 to 21 times in the real halves.

## 11. Limits

- Twin graphs are half artificial. The shuffled half may be easier to recognise than false groups inside real structure.
- Six of the eight units are Facebook ego-networks, so the result mostly describes that kind of graph.
- No attributes are used, while UCoDe and DSF-OCD were designed for them.
- Labels are incomplete: "in between" may include real communities.
- NOCD and DSF-OCD share a training objective, so they are not independent evidence.

## 12. Order of work after approval

1. Code and checks. 2. Timing on spare graphs. 3. Freeze. 4. Run. 5. Analysis, once. 6. Decision with you, then figures and manuscript.

Code so far: `experiments/stage5/samples.py` (samples), `twins.py` (twin graphs), `feasibility.py`.

## 13. Details fixed before freezing

- **Change from the approved draft:** the draft replaced a sample sharing over 10% of its nodes with an earlier one. The labelled Amazon communities lie so close together that this almost never succeeded, so each sample now avoids all nodes used before. No detector had been run on the main samples.
- **False discovery rate:** 0 for a graph where nothing is kept; averaged over the three runs, then over the unit's graphs.
- **Retention:** summed over the unit's graphs before dividing, so graphs with few labels do not dominate. For rules that use one run, the denominator is still the detector's own runs on all edges.
- **"Fewer than 10 before any rule":** totals over the unit's graphs, averaged over the three runs. Both versions must reach 10.
- **Labels:** 3 members up to half of the original graph.
- **Our test:** chains stop early once a decision is certain; decisions are unchanged.
- **OSLOM:** homeless nodes stay single (`-singlet`), as in stage 4. OSLOM alone uses its default number of runs.
- **Part C** keeps degrees only, not triangles. The cut-off from a shuffled copy is the highest stability seen in it.
