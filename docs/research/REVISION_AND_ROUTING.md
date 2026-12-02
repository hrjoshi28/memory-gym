# MemoryGym · Revision and learned routing

The late-anchor studies separated what a writer preserves from what its reader can reach. These two studies ask what the same state must retain to support future edits, and what a learned scheduler adds when every reader receives the same prepared facts.

## The deletion interface changes the necessary state

With idempotent set deletion, an exact reader that supports arbitrary absent-edge delete requests needs at least $n^2$ bits on the construction below. For ordinary additive graph streams, randomized linear sketches recover a final spanning forest in $\widetilde O(n)$ space with high probability. A signed update to a sketch has known weight. An idempotent deletion request needs to determine whether it has an effect. The common-suffix proof uses both present and absent deletes, so it supplies no lower bound for the promised-present interface. The comparison also changes the correctness requirement from exact to high-probability recovery. [Ahn, Guha, and McGregor, Theorem 3.1](https://people.cs.umass.edu/~mcgregor/papers/12-dynamic.pdf)

Take two $n$-vertex sets and a public hub connected to all $2n$ vertices. The prefix includes one independent bit for each possible edge between the sets. The hub makes initial connectivity identical for every one of the $2^{n^2}$ optional-edge assignments. Prefix records have fixed positions and length.

After encoding, a public query chooses one optional edge $(i,j)$. A common idempotent deletion suffix deletes the hub edges and all optional edges except $(i,j)$. The surviving connectivity answer is exactly that edge's bit. If two different assignments had the same stored state, choose an edge on which they differ and replay its common suffix. The reader would have to produce two different results from the same state. An exact state must therefore be injective in the optional bits, so fixed-width storage requires at least $n^2$ bits. The bound assumes that the retained state is the only history-dependent information available after the prefix, and that the delete API treats deletion of an absent edge as a no-op.

The benchmark also tests a shorter suffix. Remove the hub spoke to left vertex $i$ and the other $n-1$ optional edges incident to it. The vertex is isolated exactly when $(i,j)$ was absent. This gives the same information argument using $n$ deletions. Lean verifies the sparse suffix length and its distinguishing answer. The theorem gives the same fixed-width lower bound when the interface requires exactness only for suffixes of length at most $n$. [Lean proof](../../proofs/GraphRevision.lean)

The argument has an approximate version. Let $X$ be the uniform $n^2$-bit optional-edge vector, and choose the isolated edge uniformly and independently after encoding. Each decoder produces one coordinate estimate with marginal error $e_i$. For mean bit error $\epsilon\le 1/2$, binary conditional entropy and concavity give

$$
H(X\mid S)\le \sum_i H(X_i\mid S)\le\sum_i h_2(e_i)\le n^2 h_2(\epsilon).
$$

Since a $B$-bit state provides at most $B$ bits about $X$, the same protocol gives $B\ge n^2[1-h_2(\epsilon)]$. Independent public random coins can be conditioned on. This one-way Index argument gives a benchmark-specific lower bound for the specified distribution and loss.

### Measured revision behavior

The MPS experiment forks one optional bit, applies the same suffix to both histories, and compares width 8, 16, and 32. Each width and suffix combination uses 2,048 pairs. The table is for width 32 after all 1,087 dense deletions. Accuracy scores connectivity.

| State and reader | Persistent bytes | Before edits | Immediate endpoint accuracy | After repair |
| --- | ---: | ---: | ---: | ---: |
| Raw log, replay and graph search | 6,525 | 100% | 100% | 100% |
| Current graph bitset, graph search | 136 | 100% | 100% | 100% |
| Insert-only component index | 65 | 100% | 50% | — |
| Current graph bitset plus lazy component index | 202 | 100% | Abstains | 100% |

The information bound at this width is 128 B. The packed graph uses 136 B because its 64 individually mutable hub spokes take another 8 B. It captures the same exact behavior after the sparse 32-delete suffix. The stale component index has neither the edge bits nor a repair path. Its 65 B are the measured uint8 index of this implementation.

The lazy index can coalesce edits between reads. Across the three post-edit checkpoint reads at width 32, dense isolation used about 45,551 neighbor checks per history in total. Reading only at the end uses the same final active graph and one rebuild of 8,450 checks. The sparse suffix uses about 46,079 and 16,900 checks for the same schedules. Once the repaired index is available, a repeat read compares two labels without rescanning the graph. The largest reported individual graph-search scratch tensor was 4,225 B. The dense candidate-label tensor for repair was 16,900 B. These are visible buffer sizes. They exclude other live tensors and allocator effects. [MPS data](../../memory_gym/results/graph_revision_mps.json) · [Experiment](../../memory_gym/experiments/graph_revision.py)

## What a learned router adds to the same fact store

All readers share the same frozen 14 B per node. The store contains public depths and signed ancestor jumps of length 1, 2, 4, and 8. The compiler sees retained tree edges and omits every jump that crosses an erased edge. Node IDs are randomly relabeled. The anchor bit arrives at query time, and each query sees its own anchor independently. Every method uses the same trained 49-parameter binary message cell. Its supervision is the XOR truth table. A separate 61-parameter router learns from demonstrations of the longest admissible jump on small chain and binary-tree episodes. It receives the remaining depth gap, candidate lengths, and admissibility. This scope tests scheduling over supplied relations and geometry.

Evaluation uses 192 histories per topology and retention condition. After learning on chains of 24 nodes and binary trees of 63 nodes, the same weights are tested on 128-node chains, ternary trees, and random branching trees with a long backbone. Query distances are stratified. We evaluate both relation-contact caps and logical metadata-plus-payload byte caps. A shortcut decision charges four candidate IDs, an executed contact charges one parity, and the initial gap uses two depths. Local reads inspect one candidate ID. Learned search arithmetic, frozen model parameters, compilation, named working tensors, and hardware traffic are separate. Logical budget comparisons therefore isolate a design resource, while wall-clock comparisons require equivalent kernels and scratch accounting.

| Held-out 128-node random tree, 58 B logical cap | Paired accuracy, full relations | Mean logical bytes, full relations | Paired accuracy, half retained |
| --- | ---: | ---: | ---: |
| Local | 78.57% | 39.57 | 54.13% |
| Learned | 100% | 27.14 | 54.13% |
| Longest admissible jump | 100% | 27.14 | 54.13% |

At full retention, the 58 B cap admits at most 18 local steps or six shortcut steps. The paired bootstrap interval for learned minus local accuracy was $[0.2143,0.2143]$ at this setting. This interval is degenerate because the distance strata are fixed and all trials at each stratum have the same outcome. The trained policy tied the deterministic longest-jump rule across the measured conditions and budgets, for initialization seeds 324, 326, and 328. The short-distance held-out ternary condition already saturates at 100% for local under the 58 B cap. With half the raw edges removed, every disconnected path holds at the paired chance baseline. The shared store has the same allocated size at both retention levels because missing shortcuts use empty slots. [MPS data](../../memory_gym/results/learned_routing_mps.json) · [Experiment](../../memory_gym/experiments/learned_routing.py)

As a separate end-to-end baseline, the CPU parity compiler stores one byte per component label and one packed relative bit per node. At 128 nodes it uses **144 B**, compared with the shared dyadic bank's 1,792 B, and answers each query using two label bytes and two packed parity-byte reads. It reaches 100% paired accuracy at full retention and the exact retained-path accuracy under deletion. Its lower payload and direct queries include a different representation and a CPU compilation step. The same-store routing comparison holds the larger bank fixed.

### A case that separates training from information access

This fixture independently erases compiled shortcuts while keeping every one-hop edge intact. It is a separate store model. A complete compiler with raw-edge erasure emits both two-jump decompositions exactly when all ten edges survive, a property covered by a regression test. The fixture uses two geometries with identical first-vertex metadata and enumerates all 1,024 relative bit assignments in each geometry. A path of remaining depth 10 starts with valid jumps of lengths 1, 2, and 8. In one store the route via 8 then 2 is the only two-contact solution. In the other, 2 then 8 is the only solution. The evaluated two-contact path reader makes its first decision from the common metadata and uses a fixed guess until it reaches the anchor. It can certify at most one geometry per assignment, so its paired accuracy is at most 75%.

The learned router and longest-jump rule each scored **75%** using at most 22 logical bytes. A reader that inspected the candidate continuations scored **100%** in two contacts using 38 logical bytes. This demonstrates the value of additional access in a controlled state. Under a byte-only budget of 38 B an extra sequential contact is also available, so the result establishes a two-contact limitation.

### Continuous composition with the same route

A separate control keeps the relation bank and route fixed while replacing the hard reset with a sigmoid state after every hop. The incoming parity remains binary and the late anchor flips the final probability when its bit is one. We compare the hard truth-table-trained cell, that same cell with continuous feedback, and a copy fine-tuned end to end through up to six contacts without teacher forcing. Training uses every binary sequence of length six and supervises each prefix. Only the final probability is thresholded for accuracy.

Across 128-node chains and random branching trees, at full and half retention, each continuous cell made zero classification errors on 46,622 reached route-query cases. At distance 48 on fully retained chains, the local route takes 48 contacts and the dyadic route takes six. The frozen continuous cell's Brier error is about $6.3\times10^{-7}$ for both routes. Unrolled training reduces it to about $1.8\times10^{-9}$. Unreached pairs contribute chance accuracy under the paired protocol. Strict MPS and CPU reevaluation agree on counts. The result isolates continuous scalar composition on clean parity contacts. Soft routing, bundled messages, and learned storage remain open. [Runner](../../memory_gym/experiments/continuous_routing.py) · [MPS results](../../memory_gym/results/continuous_routing_mps.json)

## What these results establish

The revision result is a storage lower bound for a specified edit/query interface. The learning result shows that supervised shortcut dispatch generalizes across shapes in the supplied jump library. The deterministic policy captures the measured gains, and both policies hit the same informational limit on the paired trap. A broader learning claim would require a task where access to useful continuation evidence and the decision about what to keep both vary, with strong hand-designed routes and exact solvers on the same resources.

[Parity workloads](PARITY_WORKLOAD.md) measures how often compiling this kind of direct read pays off under changing relations.

Both main Apple MPS runs disable CPU fallback. CPU reproduced all scored revision metrics and graph payloads, and reproduced the routing counts when given the frozen MPS models.

## Reproduce

Run from the repository root in the MemoryGym Python environment.

```sh
lean proofs/GraphRevision.lean
export PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1
python -m memory_gym.experiments.graph_revision --device mps --verify-cpu \
  --seed-count 32 --batch-size 64 --output audit-output/graph_revision_mps.json
python -m memory_gym.experiments.learned_routing --device mps --verify-cpu \
  --output audit-output/learned_routing_mps.json
python -m memory_gym.experiments.continuous_routing --device mps --verify-cpu \
  --output audit-output/continuous_routing_mps.json
```

The routing command accepts `--initialization-seed 326` or `--initialization-seed 328` for the two repeats.
