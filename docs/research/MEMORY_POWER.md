# What makes one memory mechanism more powerful?

A memory mechanism maps a history to a persistent state and uses that state to answer future queries. A comparison needs the same history source, permitted queries, side information, and budgets. The order is generally partial. A cache can buy exact recall with bytes, and a learned representation can spend writes on a rule that answers unseen queries. The two strategies can trade places as the workload changes.

## An exact theory of what a state must preserve

Let $h$ be a history, $M(h)$ its state, and $a(h,q)$ the required answer to an allowed query $q$. Two histories have the same **answer function** when $a(h,q)=a(h',q)$ for every allowed query. Side information, including public keys or timestamps, is part of the declared query interface. Equivalence and counting below apply with the same side information.

**Fixed-state theorem.** An unrestricted deterministic reader can be exact if and only if every collision $M(h)=M(h')$ joins histories with the same answer function. Necessity follows by calling the reader with the same inputs. For sufficiency, choose one representative history per reachable state and use its answer function. If there are $C$ distinct answer functions, the minimum end-of-stream state is $\lceil\log_2 C\rceil$ bits. Each function needs a distinguishable state, and its class index provides the matching construction. The construction can be computationally expensive.

**Streaming theorem.** If writes can continue, compare histories by asking whether their answers agree after *every common future write sequence* and every permitted query. Under a fixed write alphabet with all suffixes permitted, this is a right congruence, meaning appending the same write preserves equivalence. The states of any deterministic exact streaming mechanism must refine this partition, since an identical state followed by identical writes remains identical. Conversely, use the equivalence class as the state, map a write to the class of the extended history, and read the answer from any representative. The class count gives the minimum number of states for an unrestricted implementation. A static answer function can be insufficient once the mechanism must keep updating.

The fixed-state equivalence, the streaming extension property, and a one-bit impossibility witness are machine-checked in [MemoryPower.lean](../../proofs/MemoryPower.lean). The class-count arguments above are mathematical proofs in the text. The distinction connects predictive sufficiency with comparison of experiments. [Shalizi and Crutchfield](https://arxiv.org/abs/cond-mat/9907176) · [Blackwell](https://doi.org/10.1214/aoms/1177729032)

## A sharp bound for a rule and independent exceptions

The history reveals an unknown $d$-bit parity rule $\theta$ through basis observations and $r$ independent fair bits $e$ at public exception addresses. A fresh structural query $x$ asks for $\theta\cdot x\bmod 2$. The evaluation can also ask for any basis coefficient and any exception bit. All $2^{d+r}$ histories are equally likely and induce distinct answer functions.

With $B$ persistent bits, at most $2^B$ histories can have *every* answer correct. For each state the decoder specifies at most one correct history. Therefore the maximum joint success probability is

$$
P(\text{all answers correct})=2^{\min(B,d+r)-(d+r)}.
$$

The bound is attainable. Store any $\min(B,d+r)$ coordinates and guess zero for the others. Joint success occurs exactly when all omitted bits are zero. An efficient allocation still depends on the queries.

If $k$ of $d$ rule bits and $l$ of $r$ exception bits are retained by this coordinate encoder, its basis and exception error rates are $(d-k)/(2d)$ and $(r-l)/(2r)$. A novel query excludes the zero vector and the basis vectors. Of the $2^d-1-d$ remaining masks, $2^d-2^k-(d-k)$ touch at least one omitted coordinate, giving the exact novel-query error

$$
D_{\text{novel}}=\frac{2^d-2^k-(d-k)}{2(2^d-1-d)}.
$$

For *any* $B$-bit representation, an additional necessary condition on the mean basis and exception error rates is

$$
d[1-h_2(D_{\text{basis}})]+r[1-h_2(D_{\text{exception}})]\le B,
$$

where $h_2$ is binary entropy. Condition on the stored state, bound each bit's conditional entropy by the binary entropy of its decoding error, and use concavity within each group. This bounds achievable error pairs. The coordinate encoder provides explicit points and the exact joint-success optimum. [Shannon, *Coding Theorems for a Discrete Source with a Fidelity Criterion*](https://gwern.net/doc/cs/algorithm/information/1959-shannon.pdf)

For hidden exception addresses the cost can grow even when the exception count stays fixed. If exactly $r$ of $n$ known candidate keys have flipped parity answers, the query family includes the clean basis and all $n$ candidate answers, and the support is arbitrary, there are $2^d\binom{n}{r}$ distinct answer functions. The fixed-state theorem then gives $d+\lceil\log_2\binom{n}{r}\rceil$ bits. Ranking the support among $r$-subsets attains the end-of-stream bound. Its streaming update cost and the effect of noisy or nonidentifiable rules are open in this study.

## Experiment 1 · Exhaustive physical capacity

The MPS benchmark enumerates all 65,536 histories with $d=r=8$, every basis and exception query, and all 247 novel parity masks for each history. It checks actual allocated storage in a `torch.uint8` payload containing zero, one, or two bytes per history. The public layout is fixed for each allocation. Decoding receives that payload and public query information. The harness keeps source data separately for scoring.

| Persistent bytes | Rule bits retained | Exception bits retained | Basis error | Novel parity error | Exception error | Joint success |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 50% | 50% | 50% | 1 / 65,536 |
| 1 | 0 | 8 | 50% | 50% | 0% | 1 / 256 |
| 1 | 4 | 4 | 25% | 47.77% | 25% | 1 / 256 |
| 1 | 7 | 1 | 6.25% | 25.71% | 43.75% | 1 / 256 |
| 1 | 8 | 0 | 0% | 0% | 50% | 1 / 256 |
| 2 | 8 | 8 | 0% | 0% | 0% | 100% |

All eleven allocations match the analytic integer counts. CPU and MPS counts agree exactly. The two one-byte endpoint encoders are provably incomparable on the query families. They attain the same joint ceiling, but each can answer questions that the other's state has discarded. The one-missing-coefficient case shows why individual recall quality can be a poor predictor of compositional generalization.

This capacity control uses known structure and public addresses. The existing continuous/quantized v2 sweep uses float round-and-rescale and has a different contract. [Packed capacity code](../../memory_gym/experiments/packed_capacity.py) · [v2 quantization](../../memory_gym/experiments/runner.py)

### Hidden exception addresses

The second packed control gives the writer the clean basis and all eight candidate answers, then requires its state alone to distinguish which candidate answers flipped. With zero, two, and four flips, the exact budget rises from **8 to 13 to 15 bits**. The byte-packed runs verified the maximum joint success at one byte as 100%, 3.571%, and 1.429%, respectively. Two physical bytes suffice for both nonzero cases. The encoder packs a joint rank for the rule and support, and an under-budget state keeps its low bytes. For uniform histories this attains the counting limit because every reachable code has one correctly reconstructed history. CPU and MPS again agree on all integer counts.

## Experiment 2 · Freeze the writes and change the reader

The M4 replication uses 512 histories per world, 32 chronological writes per history, and paired seeds across operators. Each seeded batch has 16 independently drawn histories. The source is affine in 8 dimensions with 0%, 25%, or 50% arbitrary residual exceptions. Both the 16-slot FIFO and the 32-slot full archive keep raw pairs and return exact stored values on key hits. On misses, the same frozen state is read with cosine softmax, ordinary ridge, or 12 iterations of Huber reweighted ridge. The Huber threshold is 0.525, inherited from the hybrid's robust update cutoff. The linear readout family is given to both refitting and structural mechanisms.

| Reader in the 25%-exception world | Persistent bytes | Exception MSE | New-key OOD MSE |
| --- | ---: | ---: | ---: |
| FIFO with cosine lookup | 1,024 | 0.18275 | 0.28761 |
| FIFO with Huber refit | 1,024 | 0.17086 | 0.24634 |
| Online ridge | 612 | 0.16061 | 0.08724 |
| Rule plus residual slots | 1,002 | 0.05505 | 0.01977 |
| Full archive with ordinary ridge | 2,048 | 0 | 0.08724 |
| Full archive with Huber refit | 2,048 | 0 | 0.03574 |

- Under the 1 KiB persistent-state cap, the hybrid had the lowest mean error on both query groups at 25% and 50% exceptions. In the clean world, online ridge led the capped mechanisms on both groups. At 25%, the paired 95% bootstrap intervals for hybrid minus online ridge were $[-0.1070,-0.1041]$ for exception MSE and $[-0.0694,-0.0656]$ for OOD MSE. Resampling uses the 32 seed batches as units. The JSON also includes intervals against each fixed baseline.
- The full archive with ordinary ridge reproduced online ridge's predictions before the exact-hit override within $1.81\times10^{-5}$ across the three worlds. With Huber refitting on the same archive, new-key MSE fell from 0.08724 to 0.03574 at 25% exceptions. The estimated hybrid–archive crossover moved from 55% to 22.5% exception queries. The paired 95% interval for the Huber crossover is 21.4%–23.6%. These are interpolated mean risks under a fixed mixture of the two query groups.
- In the 25% world, median synchronized MPS write, read preparation, and query times for a batch of 16 histories were 19.38, 0, and 2.41 ms for the hybrid and 0.45, 6.46, and 0.38 ms for the Huber full archive. The query stage answers 128 queries per history, including 32 in-distribution queries outside the reported MSE comparison. Times include dispatch and synchronization. Temporary fit workspace, warmup, and input generation are outside persistent-state accounting. Compute budgets were unmatched. The study measures batched latency and persistent bytes.

The experiment distinguishes a readout limitation from loss of information at write time. Switching the reader improves the full archive using the same stored records. Giving the FIFO the stronger reader still leaves it with the most recent 16 pairs. The current hybrid pays extra write work to use information across the stream, and its implementation can lose on latency even when it leads on capped-state error. [Raw paired-run results](../../memory_gym/results/memory_power_mps.json)

## How to claim dominance in MemoryGym

Let a workload $\mathcal T$ specify a distribution over histories followed by interleaved updates and queries, the public information available at each operation, and a loss $L$ on the answer transcript. For a mechanism class $\mathcal A$ and a declared cost model, define its resource–distortion frontier as

$$
D_{\mathcal A}(B,C_w,C_r,K;\mathcal T)
=\inf_{m\in\mathcal A\,\text{meeting the budgets}} \mathbb E_{\mathcal T}[L(m)].
$$

Here $B$ caps persistent state, $C_w$ bounds update work, $C_r$ bounds read preparation and access, and $K$ bounds the sequential computation depth available to the reader. The workload must specify whether costs are measured per operation or over the whole transcript and where deferred repair is charged. The exact state theorems bound $B$ even with unrestricted computation. The path workload gives empirical points for exact policies as edit/read order changes. [Parity workloads](PARITY_WORKLOAD.md)

For several query losses, compare attainable error vectors at common budgets. One mechanism dominates on that family if it can meet or improve every error vector achievable by another and strictly improve at least one. A point comparison establishes an advantage for the tested configurations. A theorem for an architecture class needs a simulation argument or a lower bound that covers all its allowed implementations.

[Structure discovery](STRUCTURE_DISCOVERY.md) removes the clean-basis shortcut in a noisy world with three possible rule families. It compares learned early routing, robust preset selectors, and deferring the family choice under one persistent-state cap. To compare compute costs, over $K$ read batches count $C_{\mathrm{write}} + C_{\mathrm{prep}} + KC_{\mathrm{read}}$ when preparation can be reused. Charge any retained fit coefficients along with addresses, scales, and optimizer state. Peak scratch bytes and synchronized latency remain separate resource dimensions.

## Reproduce

Run from the versioned checkout root. `python` is the environment with PyTorch installed. The script runs on MPS without CPU fallback, then checks exact counts and M4 means against CPU. It writes a separate result file.

```sh
lean proofs/MemoryPower.lean
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 python -m memory_gym.experiments.memory_power \
  --device mps --verify-cpu --output audit-output/memory_power_mps.json
```

Lean 4.36.0 checked the proof file. PyTorch 2.15.0 reported an available MPS backend. The saved run matched CPU M4 means to $4.10\times10^{-8}$ at worst. The full run on the local Mac took 5.84 seconds before the CPU reference. These timings describe this run.
