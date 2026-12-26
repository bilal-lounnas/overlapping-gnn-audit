# Gate 1 protocol: the triangle-aware test

**Frozen before the run.** Hashes: `results/triangle_gate/FREEZE.json`. Pilots on other seeds were seen first and shaped this protocol; they are described below. No graph here comes from a GNN.

## The test

Statement 9 of the [proposal](02_phase2_proposal_v4.md): shuffle the hidden edges while holding fixed the degrees, the other communities' hidden counts **and the number of triangles in the whole graph**.

**Change from version 4: how the chain moves.** Version 4 planned blocks of swaps. Instead, the chain may leave the fixed triangle count t₀ with Metropolis weight exp(−λ|t − t₀|), and time is counted only at visits to t₀.

*Why it stays valid [Derived, not independently checked].* The full chain is reversible for the weight w(G) = exp(−λ|t(G) − t₀|). For two graphs G, G′ with t = t₀, every path from G to G′ outside the fiber has the same probability as its reverse, because w(G) = w(G′) = 1. So the chain watched at visits to t₀ is symmetric on the fiber, which is all that [proofs, section 3](03_proofs.md) requires. λ is a constant. A finite chain starting on the fiber returns to it with probability 1. The code stops with a recorded failure if a walk exceeds 100 times its nominal length; this has not been part of the proof, so failures are counted.

**Checked by enumeration** (`tests/test_triangle_test.py`): 57 small fibers, λ ∈ {0.3, 1, ∞}; the watched chain is symmetric and no p-value level exceeds its bound, also when the chain is reducible. The law of C under triangle dependence and the production code were checked as well.

## What the pilots showed

Share of graphs without planted communities that had a certified set (60 graphs each, chain length in multiples of the hidden edges, λ = 2):

| Graphs | Current test | 4× | 16× | 64× | 256× |
|---|---|---|---|---|---|
| 25% triangle closure | .17 | .02 | .08 | .08 | .15 |
| 50% triangle closure | .92 | .03 | .25 | .50 | .60 |
| 25%, then reshuffled with fixed triangle count | .55 | .02 | .02 | .02 | .02 |
| 50%, then reshuffled with fixed triangle count | 1.00 | .00 | .02 | .02 | .02 |

Where the assumption holds, the new test behaves well at every length. Under triangle *closure*, short chains look safe only because they have hardly moved. **Choosing short chains would pass the gate for the wrong reason, so the decision uses long chains.** On this evidence a failure is likely.

## Design

α = 0.05, Benjamini-Yekutieli, 20% hidden, ρ ≥ 0.10. Same graphs, splits and families for every variant. Cells and counts: [triangle_gate.json](../configs/triangle_gate.json).

| Variant | λ | Length | Role |
|---|---|---|---|
| current | n/a | 4× | Degree-only test |
| **long** | 2 | 64× | **Decides the gate** |
| longer | 2 | 256× | Convergence check, graphs without communities only |
| short | 2 | 4× | Reported, does not decide |
| short_rigid | ∞ | 4× | Reported, does not decide |

## Decision rule (as approved in version 4)

Gate 1 passes if, for **long**:

1. on 200 graphs with 25% closure, the upper 95% limit of the share with a certified set is at most 0.10, and
2. on planted graphs at degrees 10 and 30, power is at least 80% of the current test's.

Rule 2 is easy here because the current test has power near 1 in those designs. Weak communities and small sizes, with and without 25% closure, are therefore reported too; they do not decide.

**Validity.** On graphs where the assumption holds (no closure, or reshuffled with fixed triangle count), an interval entirely above 0.05 would contradict the derivation and stop the project's use of it. The reshuffled graphs are only approximately uniform, since their walk is finite.

A failed walk counts as "nothing certified" and is listed. No replicate is dropped.

**Reductions decided on running time, before results:** 60 graphs in weak and size cells, 40 and 20 in the two base cells.

## Changes after freezing

None so far.
