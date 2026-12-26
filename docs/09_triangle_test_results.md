# Gate 1 results: the triangle-aware test

Run under the [frozen protocol](08_triangle_test_protocol.md): 1,500 graphs, no failed walk, hashes unchanged, no protocol change. The false-alarm counts of the current and the deciding test were recounted separately and agree. All graphs are synthetic, without a GNN.

## Decision: Gate 1 fails

| Rule for the deciding variant (long chains) | Required | Observed | |
|---|---|---|---|
| False alarms at 25% triangle closure, upper 95% limit | ≤ 0.10 | 0.14, limit **0.196** | **Fail** |
| Power against the current test, degrees 10 and 30 | ≥ 80% | 100% and 100% | Pass |

Under version 4 this is reported as a negative result, and we decide together before stage 2.

## False alarms

Share of graphs without planted communities that had a certified set:

| Graphs | Transitivity | n | Current test | Triangle-aware (95% interval) |
|---|---|---|---|---|
| **Assumption holds** | | | | |
| No closure | .07 | 200 | .005 | .005 [.000, .028] |
| 25%, reshuffled with fixed triangle count | .10 | 200 | .595 | **.010** [.001, .036] |
| 50%, reshuffled with fixed triangle count | .15 | 200 | 1.000 | **.010** [.001, .036] |
| **Assumption does not hold** | | | | |
| 25% closure | .10 | 200 | .190 | .140 [.095, .196] |
| 50% closure | .15 | 200 | .850 | .485 [.414, .557] |
| 80% closure | .25 | 100 | 1.000 | .680 [.579, .770] |
| 80% closure, six rounds | .38 | 100 | .510 | .240 [.160, .336] |

- **The derivation is supported where its assumption holds.** No violation was found, while the current test fails badly on the same graphs.
- **It does not solve triadic closure.** False alarms fall in every closure setting, but stay far above 5%.
- Chains four times longer gave similar rates (.145, .515, .740, .210), so the rates have largely settled.

**Likely reason (from which sets were certified, looked at afterwards).** With a fixed triangle count and nothing else, triangles gather around hubs, and the current test's false alarms are mostly the hub set. Closure instead creates dense spots in many places, and the false alarms are Louvain clusters. One global count cannot describe *where* triangles form.

There is also a question of definition: a dense spot made by closure is not planted, but some would call it a community.

## Power

| Design | Current test | Triangle-aware, long | Short chains |
|---|---|---|---|
| 5 communities, degree 10 | 1.00 | 1.00 | 1.00 |
| Same, degree 30 | 1.00 | 1.00 | 1.00 |
| Weak | .50 | .53 | .43 |
| Sizes 15 to 250 | .71 | .71 | .72 |
| Weak, 25% closure | .26 | .27 | **.16** |
| Sizes, 25% closure | .65 | .65 | .62 |

With long chains there is no visible loss of power. In these tests the triangle-aware version was never clearly worse than the current one, but it needs about 15 times the computing time with long chains.

## Short chains would have passed

Both short-chain variants meet the two gate rules (false alarms .050 and .015 at 25% closure). We do not count this as success:

- their false alarms rise as soon as the chains are lengthened (.095 to .485 at 50% closure)
- they lose 38% and 65% of the power for weak communities in triangle-rich graphs

They are quiet because they have barely shuffled the graph, not because they model triangles correctly.

## Consequences for claims

| Claim | Status |
|---|---|
| Statement 9: valid when the triangle assumption holds | Derived, checked by enumeration and simulation, **not independently reviewed** |
| The test is safe on triangle-rich networks in general | **False** |
| Error rates are controlled on real networks | **Must not be claimed** |
| The triangle-aware test reduces false alarms caused by triangles | Observed in all six triangle-rich settings |

## Limits

- 500 nodes and average degree 10 for false alarms. Only one closure process was used.
- Candidate sets came from Louvain, degrees and random draws.
- The reshuffled graphs are only approximately uniform.
- The present code stores an N × N bit matrix, which suits a few thousand nodes but not the MAG graphs.

## Reproduce

```
python -m pytest tests/test_triangle_test.py
python experiments/triangle_gate.py            # 39 minutes on five cores
python experiments/analyse_triangle_gate.py
```

Pilots (other seeds): `experiments/pilot/triangle_pilot.py`, `triangle_convergence.py`.
