# MemoryGym · Controls prompted by the two reviews

The first review asks what is gained by keeping multiple interpretations of a history. The second asks whether that gain survives stronger inference, an order-sensitive task, and a broader view of costs. These controls address those questions with the existing generators and memory operators. The stationary mixed-rule problem remains a model-selection and recall probe. The temporal test requires a different output when the same records arrive in a different order.

## Which claims the controls test

| Control | Held fixed | Intervention | What it measures |
| --- | --- | --- | --- |
| Commitment timing | All three fits, final coefficients, query keys, raw-record allocation | Choose a family from scores available after 12, 16, 20, 24, or 32 writes | Value of later evidence for the family choice |
| Covariance packing | RLS update and read rule | Retain only the independent entries of each symmetric matrix | Storage cost of the representation and finite-precision parity |
| Full-archive inference | All 32 raw records and fresh-query targets | Change the reader and disclose or withhold the exact corruption count | Inference quality with identical archived evidence |
| Paired temporal order | Exact multiset of writes and fresh probes | Exchange the two blocks in $A\to B$ and $B\to A$ | Dependence of the current-rule prediction on order |
| Returning rule | Middle $B$ block, new $A$ observations, probes, checkpoint times | Replace earlier $A$ exposure with an independent $C$ block | Benefit of having seen $A$ before a disruption |

The timing test keeps all three fits alive through the final observation for every condition. A single early decision can be recorded in a one-byte tag. Any additional checkpoint tags in the experiment are evaluator telemetry. This separates deciding earlier from deleting alternatives earlier. The tighter median selector and rule-plus-record trade-off remain useful comparisons in the original [structure-discovery run](STRUCTURE_DISCOVERY.md).

In exact arithmetic a symmetric $4\times4$ inverse covariance needs 10 entries. With four coefficients and one score per candidate, three packed candidates use $3(10+4+1)\times4=180$ B. Three raw FP32 key-value records add 60 B. Scratch space to expand triangles or solve the initial fit is a separate cost. Numerical parity tests apply to the actual retained tensor buffers.

## Stronger inference from the same archive

For residual $u=y-f(x)$ and a known exception magnitude $a$, assigning a signed exception removes $u^2-(|u|-a)^2=2a|u|-a^2$ from the squared error. At fixed coefficients, the best assignment under an exact count $k$ chooses the $k$ largest $|u|$ and assigns their signs. When the count is withheld, a free assignment uses a shift when $|u|>a/2$. A multistart numerical solver alternates these assignments with coefficient fits across the three candidate families. Family IDs, coefficients, and exception masks are evaluator data. The baseline uses the public observation law and approximates the joint profile optimum.

An exact *marginal* likelihood would sum over all allowed exception assignments. If $a_t$ is the Gaussian density of the unshifted residual and $b_t$ is the mean of the two shifted densities, the count-conditioned likelihood is the coefficient of $z^k$ in $\prod_t(a_t+z b_t)/\binom{T}{k}$. This distinction matters when several assignments are plausible.

## A temporal lower bound from paired histories

For the two histories with the same bag of records, an order-invariant state followed by a deterministic reader produces the same answer $p$ to a common query. If the two current rules require $a$ and $b$, the balanced paired risk satisfies

$$
\tfrac12\bigl(\|p-a\|^2+\|p-b\|^2\bigr)
=\bigl\|p-\tfrac12(a+b)\bigr\|^2+\tfrac14\|a-b\|^2.
$$

A midpoint answer attains the lower bound when both targets are available. This separates the loss of order information from an imperfect regression fit. The paired $A\to B\to A$ intervention asks a different question. Earlier exposure may help predict the returning rule. That benefit can come from retained statistics, stored records, or a model of the old regime. Attributing the benefit requires an intervention that distinguishes those possibilities.

## Apple MPS results

Each condition uses 2,048 paired histories, with 32 seed batches of 64 histories. CPU and MPS agree under the recorded tolerances. Apple MPS ran with CPU fallback disabled.

- **Same coefficients, later choice.** At 25% corruption, fresh-key MSE fell from 0.2792 at write 12 to 0.1954 at write 24 and 0.1533 at write 32. The paired 95% interval for late minus early MSE was $[-0.1525,-0.1014]$. At 50%, MSE fell from 1.5182 to 1.2076. The final dense rule state is 252 B, and an independent early-choice reader needs one extra byte.
- **Pack the estimator before changing it.** The dense and packed rule states were 252 and 180 B after the prefix. Family selections agreed on every measured history, and maximum fresh prediction disagreement was $4.3\times10^{-6}$. Three retained records raised the packed state to 240 B and lowered exception MSE from 8.3735 to 4.8265 at 25% corruption and from 8.1460 to 5.5504 at 50%. Fresh MSE and the packed rule state stayed the same in the observed runs when adding those slots. The common raw prefix itself uses 240 B, so both packed variants have a 240 B peak persistent payload.
- **Archive error depends on the observation model.** At 50% fixed-magnitude corruption, the 640 B Huber archive gives 0.16541 MSE. The fixed-law profile search gives 0.000372 with the count supplied and 0.000991 with it withheld. Varying true corruption magnitudes uniformly over $[2,4]$ increases these to 0.02445 and 0.02501, while Huber gives 0.15977 on that sensitivity condition. The profile search uses the nominal $±3$ law in both worlds. Inference work and scratch space differ across readers.
- **Order and prior exposure are different benefits.** At 16 writes per phase, the empirical order-invariant floor is 0.4983. Full-archive ridge gives 0.5837 and 80 B forgetting ridge gives 0.1189. After 64 writes per phase the floor is 0.4995 and forgetting ridge gives 0.0000078. The short-phase forgetting ridge's prior-exposure gain averaged over the first eight return writes is 0.209 overall and 0.171 among the 727 histories where both paths had adapted to $B$ before $A$ returned. Long-phase gain is 0.00169. The full archive has a large apparent return advantage but zero histories meeting the prior-$B$ adaptation threshold in both paths, consistent with blended stale estimates. FIFO ridge adapts well to $B$ but has zero return advantage after dropping both initial blocks.

[Raw MPS results](../../memory_gym/results/review_controls_mps.json)

## Scope and follow-through

These runs examine three mechanisms: when evidence is consulted, how the same observations are decoded, and which temporal distinctions a state preserves. The memory ratio uses raw FP32 history bytes as a reference. A persistent state measurement covers tensors retained across writes. Wall-clock, scratch space, shared parameters, and training are distinct resources. An end-to-end comparison still requires matched compute and scratch budgets.

MemoryGym already includes associative recall, ordered sequence prediction, edits, two-hop composition, lagged recall, and a single rule switch. The review controls extend the rule-switch study with a same-record order test and an exposure-matched return test. Larger learned baselines, held-out dynamics, and external task prediction remain the tests of broader validity. [Relational routing](RELATIONAL_ROUTING.md) adds a separate late-anchor XOR test to isolate what is preserved from what a reader can reach. Canonical token MQAR is a useful bridge from the current controlled associative tests. MAD illustrates how to test whether synthetic probes predict resource scaling elsewhere. [Zoology](https://arxiv.org/abs/2312.04927) · [MAD](https://proceedings.mlr.press/v235/poli24a.html)

## Reproduce

From the repository root with the MemoryGym Python environment active:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 \
  python -m memory_gym.experiments.review_controls --device mps --verify-cpu \
  --output audit-output/review_controls_mps.json
```

Use `--device cpu` for the CPU path. For a smoke run, set `--seed-count 2 --batch-size 4`. These results are separate from the saved v2 suite and the original structure-discovery run.
