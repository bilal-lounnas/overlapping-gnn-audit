# Gate 1, last attempt: triangle counts fixed at every node

**Frozen before the run.** Hashes: `results/node_triangle_gate/FREEZE.json`. Approved by the project lead as the **last** attempt on the triangle problem: if it fails, no further version is tried. Synthetic graphs only, no GNN.

## The test

[Gate 1](09_triangle_test_results.md) failed because one total triangle count cannot say *where* triangles form. Here the shuffle keeps the number of triangles **at each node** of the whole graph, together with the degrees and the other communities' hidden counts.

**Statement 10 [Derived, not independently checked].** Suppose P(A) ∝ exp(Σ a_u d_u + Σ η_j T_j + Σ_v τ_v t_v(A)), where t_v is the number of triangles at node v. Given B, the degrees, the other counts and all t_v, the hidden edges C have probability proportional to exp(η_k T_k), because every other term is constant. The proof of statement 9 then applies unchanged. Statement 9's model is the special case where all τ_v are equal, so graphs with a fixed total triangle count also satisfy the assumption here.

**The chain.** A swap that would change any node's triangle count is rejected. This is a symmetric chain on the allowed graphs. It may be unable to reach all of them; the p-value stays valid but power can be lost.

**Checked by enumeration** (`tests/test_triangle_test_node.py`): 46 small fibers, including reducible cases; symmetric, no level above its bound; code compared with the definition.

## What the pilots showed (other seeds)

- **Leaving the allowed graphs does not help.** A version with temporary violations (penalised, bounded excursions) moved no further and was slower, so the plain chain is used.
- **Edges inside triangles hardly move.** After a chain 32,768 times the number of hidden edges, 49%, 32% and 7% of them had been replaced at 0%, 25% and 50% closure. Full mixing is not affordable.
- **False alarms and power, few graphs:**

| Pilot graphs | n | Current | 16× | 64× | 256× |
|---|---|---|---|---|---|
| False alarms, 25% closure | 40 | .18 | .00 | .03 | .05 |
| False alarms, 50% closure | 30 | .87 | .00 | .00 | .00 |
| Power, base, degree 10 | 5 | 1.00 | 1.00 | 1.00 | 1.00 |
| Power, weak | 10 | .62 | .14 | .26 | .32 |
| Power, weak, 25% closure | 10 | .32 | .02 | .02 | .02 |
| Power, base, degree 30 | 3 | 1.00 | .33 | not run | not run |

**Expectation stated in advance:** rule 1 probably passes and rule 2 probably fails at degree 30.

## Design

As in [protocol 08](08_triangle_test_protocol.md): α = 0.05, Benjamini-Yekutieli, 20% hidden, ρ ≥ 0.10, same graph designs, **new seeds**. Cells: [node_triangle_gate.json](../configs/node_triangle_gate.json).

| Variant | Length | Role |
|---|---|---|
| current | 4× | Degree-only test |
| **node** | 64× | **Decides** (same length as the deciding variant of Gate 1) |
| node_longer | 256× | Check of chain length: closure cells and, on the first 10 graphs, degree 30 |
| total | 64×, λ = 2 | The test that failed Gate 1, closure cells only |

## Decision rule (unchanged)

For **node**:

1. on 200 graphs with 25% closure, the upper 95% limit of the share with a certified set is at most 0.10, and
2. on planted graphs at degrees 10 and 30, power is at least 80% of the current test's, at each degree.

`node_longer` cannot rescue a failure or overturn a pass, but is reported beside it.

**If the rules pass but weak communities lose more than 20% of their power**, with or without closure, the report must say that the test is safe mainly because it detects less.

**Validity.** As in protocol 08: an interval entirely above 0.05 in the cells without closure or with a fixed total count would contradict the derivation.

**Replicates, set by running time before results:** 200 (null), 100 (80% closure), 40 (weak, sizes, degree 10), 20 (degree 30).

## Changes after freezing

None so far.
