# Stage 4 protocol: does certification mean anything on real graphs?

**Superseded 2026-12-23 by the [stage 5 draft](21_stage5_protocol.md).** **DRAFT, written on 2026-12-21 while stage 3 was running and before any stage 3 result was seen. Not frozen, not approved, nothing run or downloaded.** It may need changes once stage 3 is known.

**Q5 ([version 4](02_phase2_proposal_v4.md)).** Certified communities agree with labels better than *equally large* uncertified ones.

## 1. What stage 2 changes

Triangles alone make the current test certify something on 86-100% of graphs without communities (SLPA 27%). So on a real graph:

- "certified" means *more internal edges than degrees and the other communities explain*, nothing more;
- the number of certified communities is not evidence that communities exist;
- what can still be asked is whether certification **ranks** a detector's own communities usefully. That is Q5.

## 2. Graphs, and problems found while drafting

Version 4 named eight graphs on which neither NOCD nor the test has been run.

| Graph | Nodes | Communities | Median size | State |
|---|---|---|---|---|
| Facebook 0, 107, 3437, 3980 | to be read | to be read | to be read | **Not here. Needs a download from SNAP and your approval** |
| MAG Chemistry | 35,409 | 14 | 3,004 | Here |
| MAG Medicine | 63,282 | 17 | 5,542 | Here; about 12 hours on one core for the test alone (earlier estimate) |
| Amazon subgraph | 16,716 | 1,517 | 10 | Here |
| DBLP subgraph | 93,432 | 4,961 | 8 | Here |

**Problem 1: Amazon and DBLP do not fit the design.** They have thousands of communities of about ten nodes. A detector told to return 20 or 50 groups finds groups hundreds of times larger, so its match with labels is near zero whether certified or not. Asking for thousands of groups is not feasible on this computer.
*Proposed:* use 10 connected samples per network, each grown from random labelled communities to about 2,000 nodes. The average over samples counts as **one** graph. The sampling favours labelled regions; this is reported.

**Problem 2: MAG may leave nothing to compare.** With communities of thousands of nodes, the test may certify all of them.
*Proposed:* a graph with fewer than 5 certified or 5 uncertified communities over all seeds is reported as *not evaluable* and is not counted as a success.

**Problem 3: four of the eight are Facebook ego-nets**, like six of the eight already used. Results would mostly describe one kind of network.

## 3. Runs

NOCD, UCoDe and DSF-OCD; attributes where the graph has them; K = 50 (20 below 200 nodes); 80% of edges for fitting; 5 seeds (3 on MAG). Settings as in stage 2 otherwise. Memory on MAG Medicine is unknown for UCoDe and DSF-OCD and is checked before freezing.

## 4. Measurements

- **Main:** for every certified community, its best F1 with any label community, minus the mean best F1 of uncertified communities from the same run whose size differs by at most a factor 1.25. Unmatched ones are left out and counted. Averaged per run, then per graph.
- **Second, equally important for the interpretation:** the same with matching on size **and** strength (internal edges over expected, on the 80%, within a factor 1.25). If the advantage disappears, certification adds nothing to simply sorting by strength, and the paper says so.
- Reported everywhere: share certified, precision, recall, ONMI, Omega, coverage, before and after the test, including where the test lowers them.
- The per-node triangle test on graphs below 5,000 nodes: which communities survive both nulls. Descriptive, since that test failed its gate.

## 5. Decision rule (each detector separately)

| Verdict | Condition |
|---|---|
| **Supported** | Main difference positive on at least 7 of 8 graphs (one-sided sign test, p = 0.035). With 7 or 6 evaluable graphs: positive on all of them (p = 0.008 or 0.016) |
| **Open** | Fewer than 6 evaluable graphs |
| **Not supported** | Anything else |

The graphs already used stay exploratory. Labels are incomplete, so an unmatched community is not necessarily false.

## 6. Decisions needed from you

1. Download of the Facebook ego-nets from SNAP. Size and checksum handling will be stated when asking.
2. The sampling proposed for Amazon and DBLP.
3. Whether to include MAG Medicine, given its cost.

## 7. If stage 3 goes against us

If a simple signal warns users as well as the test, stage 4 matters more: the test would then have to justify itself by what it says about single communities, and the strength-matched comparison would be the key result.
