# Gate 1, last attempt: results

Run under the [frozen protocol](10_node_triangle_protocol.md): 1,430 graph runs (the ten in the chain-length cell reuse the first ten degree-30 graphs), no failed walk, hashes unchanged, no protocol change, 39 minutes on five cores. False alarms at 25% closure and true communities found at degree 30 were recounted separately and agree. All graphs are synthetic, without a GNN.

## Decision: the gate fails, now on power

| Rule for the deciding variant | Required | Observed | |
|---|---|---|---|
| False alarms at 25% closure, upper 95% limit | ≤ 0.10 | 0 of 200, limit **0.018** | Pass |
| Power against the current test, degree 10 | ≥ 80% | 100% | Pass |
| Power against the current test, degree 30 | ≥ 80% | **49%** [38%, 60%] | **Fail** |

As agreed beforehand, no further version is tried. Both outcomes were expected from the pilots and written down before the run.

## False alarms: solved in every setting tested

Share of graphs without planted communities that had a certified set:

| Graphs | n | Current | Total count fixed | Per-node counts fixed (95% interval) |
|---|---|---|---|---|
| No closure | 200 | .005 | not run | .000 [.000, .018] |
| 25%, fixed total count | 200 | .580 | not run | .000 [.000, .018] |
| 50%, fixed total count | 200 | 1.000 | not run | .015 [.003, .043] |
| 25% closure | 200 | .230 | .110 | **.000** [.000, .018] |
| 50% closure | 200 | .855 | .525 | **.005** [.000, .028] |
| 80% closure | 100 | 1.000 | not run | .000 [.000, .036] |
| 80% closure, six rounds | 100 | .480 | not run | .000 [.000, .036] |

Chains four times longer gave .005 and .005 at 25% and 50% closure. No evidence against the derivation in the cells where its assumption holds.

The version with the total count fixed had .110 [.070, .162] on these new graphs, against .140 in Gate 1: it would fail again.

## Power: the price

| Design | Current | Per-node | Share of power kept (95% interval) |
|---|---|---|---|
| 5 communities, degree 10 | 1.00 | 1.00 | 100% |
| Same, degree 30 | 1.00 | .49 | 49% [38, 60] |
| Same, degree 30, chains 4× longer (10 graphs) | 1.00 | .72 | 72% [62, 84] |
| Weak | .53 | .22 | 42% [29, 54] |
| Weak, 25% closure | .23 | .05 | 22% [8, 43] |
| Sizes 15 to 250 | .72 | .63 | 87% [81, 92] |
| Sizes, 25% closure | .66 | .48 | 73% [66, 79] |

**Part of the loss comes from chain length.** On the same ten degree-30 graphs, power rose from .54 to .72 with chains four times longer. Still longer chains might reach 80% there, but a test of one graph already takes 7 minutes instead of 4 seconds. This has not been tried, and the protocol does not let the longer variant change the decision.

**The rest probably comes from the rule itself [Interpretation].** Edges inside triangles can rarely move without changing some node's count. One walk replaced 50% of hidden edges without closure, 17% at 25% closure, 2% at 50% and almost none at 80%. Where almost nothing moves, the test stays silent whether or not there is a community, so **the low false-alarm rates at 50% and 80% closure say little about its usefulness**.

## What the two attempts show together

| Held fixed | False alarms under closure | Power |
|---|---|---|
| Degrees only | High | Best |
| + total triangles | Lower, still too high | No visible loss |
| + triangles at each node | At or below 1.5% | Large loss for weak communities and dense graphs |

Among these three tests none is both safe and powerful on triangle-rich graphs. This is an observation about these tests and designs, **not** a proof that no such test exists. It fits a known difficulty: communities and closure both create triangles, so a test that explains triangles away also explains away part of the communities.

## Consequences for claims

| Claim | Status |
|---|---|
| Statement 10 (per-node version valid under its assumption) | Derived, checked by enumeration and simulation, **not independently reviewed** |
| A certificate from the per-node test is not explained by per-node triangle counts | Supported under that model, at a large cost in power |
| No certificate means no community | **Must not be claimed**, least of all in triangle-rich graphs |
| Error rates are controlled on real networks | **Must not be claimed** |
| Hypothesis Q4 (false alarms removed at acceptable power) | **Not supported** |

## Limits

- False alarms: 500 nodes, average degree 10, one closure process. Closure was not combined with degree 30.
- Degree-30 results rest on 20 graphs (10 for longer chains).
- The code stores an N × N bit matrix: suited to a few thousand nodes, not to the MAG graphs.

## Reproduce

```
python -m pytest tests/test_triangle_test_node.py
python experiments/node_triangle_gate.py
python experiments/analyse_node_triangle_gate.py
```

Pilots (other seeds): `experiments/pilot/node_mixing.py`, `node_mixing_long.py`, `node_length.py`.
