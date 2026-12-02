# MemoryGym · What the state preserves and what a reader can reach

## Where we generalized too soon

Earlier studies isolated exact capacity, robust regression, and the timing of family choice. The strongest causal result from the structure study changed the reader on one frozen state. The original early-versus-late comparison also changed what the state retained, and its largest archive errors depended on the inference algorithm. The [review controls](REVIEW_CONTROLS.md) disentangle those factors. They also add a case where the same bag of records in a different order requires a different answer.

The new reviews raise a distinct question. Given the same retained facts, can a read procedure bring together the relevant pieces within its communication and compute budget? Reachability, discarded information, and optimization difficulty are different explanations for failure. This study separates the first two with explicit ground truth.

DeepCrossAttention learns how a Transformer uses prior layer outputs in its query, key, and value projections. Tiny Recursive Message Passing studies repeated computation over a supplied constraint graph. They motivate separate experiments on access and computation depth. Here we use a fixed XOR update over observed relations with delayed query evidence. The architecture effects in learned networks and their hardware costs require separate comparisons. [DeepCrossAttention](https://proceedings.mlr.press/v267/heddes25a.html) · [Tiny Recursive Message Passing](https://arxiv.org/abs/2610.18649v2) · [Alon and Yahav on graph bottlenecks](https://arxiv.org/abs/2006.05205)

## A paired late-anchor task

Each history has four disjoint paths. Node IDs are randomly permuted, bits are independent and fair, and an independent shuffle controls write order. A write supplies the two IDs and the XOR of their bits. Each record occupies three physical bytes. The writer sees these records before learning the anchor ID, the anchor bit, or the queried node. Each query has its own anchor. The evaluator samples pairs at specified distances and sends opposite anchor bits into the same frozen state. A reader that cannot access the anchor receives indistinguishable evidence on the two versions while their correct answers differ.

We vary path length, retained records, and read procedure. The two propagation readers consume the same compact edge buffer. Local synchronous updates move information by one observed edge per round. Signed matrix squaring builds shortcuts from retained edges in read workspace. Both compose XOR by multiplying parity signs. The signed closure starts with paths of length at most one. Each squaring doubles that horizon because it includes self loops. At equal hop horizons, the two readers must give identical answers for every tested query. A parity union-find reference compiles incoming relations into component-relative offsets and uses paired direct lookups after flattening. It runs explicitly on CPU. [Task generator](../../memory_gym/tasks/relational_routing.py) · [Read procedures](../../memory_gym/experiments/relational_routing.py) · [Exact reference](../../memory_gym/operators/parity_union_find.py)

## Separate the two limits

**Reach from the late anchor.** After $K$ synchronous one-edge rounds the target depends only on input signals within distance $K$. This follows by induction over the reader's update rule. For a distance-$d$ query with $K<d$, changing the distant anchor leaves the target unchanged. The two correct answers flip, which forces 50% accuracy over the paired inputs. This bound is specific to the one-edge communication schedule.

**Recoverability from retained facts.** In a forest, independent node bits induce independent fair edge parities. Conditioned on the supplied anchor bit, any missing edge on the unique anchor-to-target path leaves the answer fair. Even a decoder given the topology needs the missing parity, since on opposite sides of the missing edge the observations admit two relative assignments. If the writer retains $b$ of the $E$ records uniformly, then at distance $d$ the exact probability of retaining the whole path is

$$
\Pr(\text{known})=\frac{\binom{b}{d}}{\binom{E}{d}}.
$$

A reader with sufficient access and a default guess reaches $1/2+\Pr(\text{known})/2$. Uniform retention applies to the final FIFO suffix because writes are shuffled independently of the data. An inference procedure which has seen and compiled every constraint operates under a different storage policy. For a public fixed forest, querying all relative answers needs at least $E$ parity bits, since neighbor queries distinguish all $2^E$ assignments. A component-relative code attains that bound when topology and membership are public. Variable relabeling and unknown components can carry additional information.

**A task where aggressive compression wins.** A single running XOR answers the XOR of all observed edge labels perfectly. In these multi-path worlds, a local path is a nonempty proper subset of the edges. Its parity is independent of the global XOR under the generator. The same summary therefore gives chance performance on the local task, even with the late anchor. This is a positive control for the value of a sufficient statistic.

## Results on Apple MPS

We tested 384 histories at each of 64 and 256 nodes. Propagation and closure run on MPS with CPU fallback disabled. CPU reproduces the integer counts and byte payloads exactly. The reference union-find has no learned parameters and executes on CPU in both runs.

| 256-node world, distance 32 | Persistent bytes | Paired accuracy |
| --- | ---: | ---: |
| Full edge buffer, 16 local rounds | 756 | 50% |
| Same buffer, 32 local rounds | 756 | 100% |
| Same buffer, 5 dense shortcut squarings | 756 | 100% |
| Half edge buffer, sufficient local or shortcut reach | 378 | 50% |
| Compiled parity union-find, full stream | 288 | 100% |

At half retention, $32$-edge paths survive with probability $2.44\times10^{-11}$. Observed survival was zero for that distance. At distance one, the half buffer gives 75.15% measured paired accuracy, close to the exact 75% expectation. At 64 nodes, the same compilation stores all relations in 72 B. The one-byte running XOR scored 100% on the global query and 50.1% and 50.5% on local queries in the two worlds.

Output accuracy and sequential depth do not give a hardware ranking. At 256 nodes, the local depth-32 route processes 774,144 directed messages per history across the 48 query pairs before the evaluator forks inputs. Five dense squarings use 83,886,080 scalar multiplications plus the additions and matrix workspace. These are different operations. Union-find charges work when compiling constraints and flattening components. Persistent bytes, scratch space, dispatch, and compute need separate accounting. [Raw MPS results](../../memory_gym/results/relational_routing_mps.json)

## Follow-up

[Revision and learned routing](REVISION_AND_ROUTING.md) tests a shared learned message cell with local, supervised shortcut, and fixed longest-valid scheduling on held-out topologies. It also adds a graph-edit control and a Lean-verified state lower bound for exact post-edit connectivity.

## Reproduce

Run from the repository root with the MemoryGym Python environment active.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 \
  python -m memory_gym.experiments.relational_routing --device mps --verify-cpu \
  --output audit-output/relational_routing_mps.json
```
