# MemoryGym · When to compile component parity

A compiled parity index answers a retained path query from two component IDs and two packed relative parities. This experiment asks when preparing that index pays for itself once the relation store can change.

## Protocol

An ordered binary-relation path has 64 or 256 vertices. A 2-bit packed edge code represents an absent edge or either parity. An edit cycle deletes an edge, reinserts it, flips its parity, and repeats the last assignment. Each policy gets identical operations within a workload. Workloads use one or 16 reads per edit, and reads occur after one or four consecutive edits. Changing the schedule changes which graph a query observes. For example, four-edit blocks include a full delete–reinsert cycle between reads.

The experiment compares five exact policies.

- Raw interval scanning stops at the first missing edge or the target.
- Eager prefix repair builds the initial index and rebuilds after each effective edit.
- Lazy prefix repair builds only when a query reaches a dirty index.
- Threshold prefix repair accumulates potential read savings since an effective edit and builds when they reach the cost of compiling. Endpoint distance can overestimate savings because a missing edge may stop a scan early.
- The incremental Fenwick index maintains missing-edge counts and parity XORs together. It touches logarithmically many tree entries per point edit or range query. A missing-edge count of zero certifies that the parity is defined.

The prefix index uses one component byte and one packed parity bit per vertex. The Fenwick tree uses two bytes per entry. All indexed policies retain the packed edge facts. The logical byte model charges data reads, effective writes, and compilation, including the initial build for eager prefix and Fenwick. A prefix query charges four byte accesses. Persistent payloads include the lazy and threshold bookkeeping fields. The logical byte metric excludes accesses to those fields, and measures neither tensor scratch nor hardware traffic or timing. All policies return exact answers, including disconnection.

## MPS results

At 256 nodes, raw, eager, lazy, threshold, and Fenwick occupy **64, 352, 353, 357, and 574 B** per history, respectively. Each cell below is the mean total logical bytes over 128 histories.

| Reads per edit | Edits per read block | Raw interval | Eager prefix | Lazy prefix | Threshold prefix | Incremental Fenwick |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | **725.8** | 8,984 | 8,632 | **725.8** | 1,524.0 |
| 1 | 4 | **766.0** | 8,984 | 3,000 | **766.0** | 1,524.0 |
| 16 | 1 | 10,718.2 | 10,904 | 10,552 | 12,314.2 | **9,201.0** |
| 16 | 4 | 11,372.7 | 10,904 | **4,920** | 7,583.3 | 9,201.0 |

At one read per edit, raw scanning ties the threshold on byte traffic and uses less persistent storage. At 16 reads per edit, Fenwick uses the fewest logical bytes with interleaved edits and reads. Lazy prefix repair takes the lead when four edits arrive in a block, rebuilding eight times per history compared with 24 interleaved builds and 25 eager builds. The tested threshold policy never strictly wins either path size. CPU reproduced the MPS counts and payloads exactly. [Runner](../../memory_gym/experiments/parity_workload.py) · [Raw results](../../memory_gym/results/parity_workload_mps.json)

## Research implications

The learned router used supervised jump selection inside a supplied store. Packed component parity changes the representation, and the workload sweep measures when its preparation cost pays off. The independently erased shortcut fixture measures how much continuation metadata a two-contact reader can access. [Revision and routing controls](REVISION_AND_ROUTING.md)

A learned compilation policy could be evaluated against an offline cost oracle and exact fixed and adaptive policies on held-out workloads. Signed permutations would test whether a reader handles order-sensitive composition beyond scalar prefix XOR. Varying the structure of the edge source under fixed edit and query rules would test distributional retention.

## Reproduce

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 \
  python -m memory_gym.experiments.parity_workload --device mps --verify-cpu \
  --output audit-output/parity_workload.json
```
