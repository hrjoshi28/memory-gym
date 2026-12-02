# MemoryGym · When to compile component parity

A compiled parity index answers a retained path query from two component IDs and two packed relative parities. This experiment asks when preparing that index pays for itself once the relation store can change.

## Protocol

An ordered binary-relation path has 64 or 256 vertices. A 2-bit packed edge code represents an absent edge or either parity. An edit cycle deletes an edge, reinserts it, flips its parity, and repeats the last assignment. Each policy gets identical operations within a workload. Workloads use one or 16 reads per edit, and reads occur after one or four consecutive edits. Changing the schedule changes which graph a query observes. For example, four-edit blocks include a full delete–reinsert cycle between reads.

The experiment compares six exact policies.

- Raw interval scanning stops at the first missing edge or the target.
- Eager prefix repair builds the initial index and rebuilds after each effective edit.
- Lazy prefix repair builds only when a query reaches a dirty index.
- Threshold prefix repair accumulates potential read savings since an effective edit and builds when they reach the cost of compiling. Endpoint distance can overestimate savings because a missing edge may stop a scan early.
- Actual-scan prefix repair accumulates positive excess above a four-byte indexed query from completed raw scans. Once the excess reaches the build cost, it compiles before the next query if the graph still has the same version. The scan that crosses the threshold is paid in full.
- The incremental Fenwick index maintains missing-edge counts and parity XORs together. It touches logarithmically many tree entries per point edit or range query. A missing-edge count of zero certifies that the parity is defined.

The prefix index uses one component byte and one packed parity bit per vertex. The Fenwick tree uses two bytes per entry. All indexed policies retain the packed edge facts. The logical byte model charges data reads, effective writes, and compilation, including the initial build for eager prefix and Fenwick. A prefix query charges four byte accesses. Persistent payloads include the lazy and both threshold policies' bookkeeping fields. The logical byte metric excludes accesses to those fields, and measures neither tensor scratch nor hardware traffic or timing. All policies return exact answers, including disconnection.

The offline comparator knows future scan costs. Between effective edits it minimizes the cost of staying raw or switching once to the index at any query. A classic ski-rental bound applies in a simpler model with a fixed common query charge, nonnegative excess rent, and the ability to stop accumulating rent at the build cost. In each epoch the offline excess cost is then the smaller of total rent and the build cost. Break-even pays at most that much before buying and at most as much again to buy. [Lotker, Patt-Shamir, and Rawitz](https://doi.org/10.1137/100794018)

The graph policy can overshoot the threshold on a single scan, and raw queries can cost less than indexed queries. For a counterexample to a factor of two, first issue long queries until the policy buys, then issue an arbitrarily long sequence of one-byte scans without edits. The policy pays four bytes per query after buying and the offline comparator can keep scanning for one byte. The ratio approaches four as the cheap tail grows. This is an analytical example with unrestricted query horizons. The finite workload sweep measures the actual policy against the offline comparator.

## MPS results

At 256 nodes, raw, eager, lazy, either threshold, and Fenwick occupy **64, 352, 353, 357, and 574 B** per history, respectively. Each cell below is the mean total logical bytes over 128 histories. Bold marks the lowest online cost.

| Reads per edit | Edits per read block | Raw interval | Eager prefix | Lazy prefix | Endpoint threshold | Actual-scan threshold | Incremental Fenwick | Offline raw/prefix |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | **725.8** | 8,984 | 8,632 | **725.8** | **725.8** | 1,524.0 | 725.8 |
| 1 | 4 | **766.0** | 8,984 | 3,000 | **766.0** | **766.0** | 1,524.0 | 766.0 |
| 16 | 1 | 10,718.2 | 10,904 | 10,552 | 12,314.2 | 12,074.6 | **9,201.0** | 8,855.6 |
| 16 | 4 | 11,372.7 | 10,904 | **4,920** | 7,583.3 | 7,829.8 | 9,201.0 | 4,918.7 |

At one read per edit, raw scanning ties both thresholds on byte traffic and uses less persistent storage. At 16 reads per edit, Fenwick uses the fewest online logical bytes with interleaved edits and reads. Lazy prefix repair takes the lead when four edits arrive in a block, rebuilding eight times per history compared with 24 interleaved builds and 25 eager builds. Actual-scan repair improves the endpoint heuristic in the interleaved case and worsens it in the grouped case. Neither threshold yields a strict win at either path size. CPU reproduced the MPS counts and payloads exactly. [Runner](../../memory_gym/experiments/parity_workload.py) · [Raw results](../../memory_gym/results/parity_workload_mps.json)

## Research implications

The learned router used supervised jump selection inside a supplied store. Packed component parity changes the representation, and the workload sweep measures when its preparation cost pays off. The independently erased shortcut fixture measures how much continuation metadata a two-contact reader can access. [Revision and routing controls](REVISION_AND_ROUTING.md)

A learned compilation policy can now be evaluated against the offline comparator and the exact fixed and adaptive policies. A held-out process with irregular read bursts would test whether past observations predict when it pays to compile. Signed permutations would test whether a reader handles order-sensitive composition beyond scalar prefix XOR. Varying the structure of the edge source under fixed edit and query rules would test distributional retention.

## Reproduce

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 \
  python -m memory_gym.experiments.parity_workload --device mps --verify-cpu \
  --output audit-output/parity_workload.json
```
