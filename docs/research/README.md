# MemoryGym research and reproduction guide

Memory mechanisms are compared under the same workload $\mathcal T$, which specifies the observed histories, the update interface, the query process, and the loss. The resource–distortion frontier $D_{\mathcal A}(B,C_w,C_r,K;\mathcal T)$ is the lowest expected loss a mechanism in class $\mathcal A$ can achieve subject to the four stated resource budgets. The studies vary one constraint or intervention at a time where possible. [Formal setup](MEMORY_POWER.md#how-to-claim-dominance-in-memorygym)

1. **Sufficiency and storage $B$.** Packed capacity tests count how many task-relevant answer functions a state can distinguish. Hidden exception addresses cost additional bits. In noisy worlds, the family of rules can remain uncertain even when the memory stores the full observation prefix. [Packed capacity](MEMORY_POWER.md) · [Noisy family selection](STRUCTURE_DISCOVERY.md)
2. **Revision and order $C_w$.** The update interface determines which histories an exact state may merge. The graph probe gives a machine-checked quadratic lower bound under idempotent set deletes, and the order, return, and reactivation probes ask whether a bounded-byte writer can adapt to an intervening regime $B$, reactivate $A$ on return, and distinguish a return from a nearby novel regime $D$. [Graph revision](REVISION_AND_ROUTING.md) · [Temporal controls](REVIEW_CONTROLS.md) · [Regime reactivation](REGIME_REACTIVATION.md)
3. **Access and depth $C_r,K$.** Swapping the reader over a frozen state isolates access losses. Late-anchor probes isolate missing facts, contact limits, and learned composition. The continuous cell control holds the route fixed and measures composition errors conditional on reaching the anchor. [Frozen readers](MEMORY_POWER.md) · [Retained paths](RELATIONAL_ROUTING.md) · [Continuous composition](REVISION_AND_ROUTING.md#continuous-composition-with-the-same-route)
4. **Amortization across operations.** Preparing answers on writes can reduce future reads, and edits can invalidate that preparation. The paired workload benchmark exposes shifts among raw scanning, incremental indexing, and rebuilding after a burst. [Exact workload policies](PARITY_WORKLOAD.md)

The mathematical results instantiate standard state equivalence, counting, entropy, and communication arguments as checkable task references. The learned controls test selection from supplied evidence and differentiable recurrence over supplied relations. Jointly learning what to retain and how to access it remains open. The older differentiable operators and saved v2 measurements are available in the [repository overview](../../README.md).

| Study | What to inspect | Code | Archived result |
| --- | --- | --- | --- |
| [Memory power](MEMORY_POWER.md) | Exact state, physical packing, and refitting from the same records | [Runner](../../memory_gym/experiments/memory_power.py) · [Lean](../../proofs/MemoryPower.lean) | [MPS](../../memory_gym/results/memory_power_mps.json) |
| [Structure discovery](STRUCTURE_DISCOVERY.md) | A learned family selector, stronger robust baselines, and deferred commitment | [Runner](../../memory_gym/experiments/structure_discovery.py) | [MPS](../../memory_gym/results/structure_discovery_mps.json) |
| [Review controls](REVIEW_CONTROLS.md) | Commitment timing, covariance packing, corruption-aware inference, and order and return tests | [Runner](../../memory_gym/experiments/review_controls.py) | [MPS](../../memory_gym/results/review_controls_mps.json) |
| [Relational routing](RELATIONAL_ROUTING.md) | Locality, shortcut reach, and erased-edge controls | [Runner](../../memory_gym/experiments/relational_routing.py) | [MPS](../../memory_gym/results/relational_routing_mps.json) |
| [Revision and learned routing](REVISION_AND_ROUTING.md) | Sparse-deletion lower bound, shared-store routing, continuous messages, and packed component parity | [Revision](../../memory_gym/experiments/graph_revision.py) · [Routing](../../memory_gym/experiments/learned_routing.py) · [Continuous](../../memory_gym/experiments/continuous_routing.py) · [Lean](../../proofs/GraphRevision.lean) | [Revision MPS](../../memory_gym/results/graph_revision_mps.json) · [Routing MPS](../../memory_gym/results/learned_routing_mps.json) · [Continuous MPS](../../memory_gym/results/continuous_routing_mps.json) |
| [Parity workloads](PARITY_WORKLOAD.md) | Exact reads with deletions, reinsertion, and changes in edit/read order | [Runner](../../memory_gym/experiments/parity_workload.py) | [MPS](../../memory_gym/results/parity_workload_mps.json) |
| [Regime reactivation](REGIME_REACTIVATION.md) | Fixed-byte dormant banks, surgical slot erasure, SNR lock-in phase diagram, learned routing, and subspace eviction | [Runner](../../memory_gym/experiments/regime_reactivation.py) | [MPS](../../memory_gym/results/regime_reactivation_mps.json) |
| [Relearning-cost allocation](RELEARNING_COST.md) | Falsifiable relearning-cost reversal, causal identifiability double-reversal, forked 3-step controls, router OOD audit, and FP16/packed compression sweep | [Runner](../../memory_gym/experiments/relearning_study.py) | [MPS](../../memory_gym/results/relearning_study_mps.json) |

## Run the checks

Run from a source checkout. The archived research runs used Apple Silicon, Python 3.13.17, PyTorch 2.15.0, and NumPy 2.5.5. The JSON files record the backend, seed configuration where applicable, and the results of CPU checks when performed. The Lean files use only Std. [Pinned Lean version](../../lean-toolchain)

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
OMP_NUM_THREADS=1 python -m unittest discover -s memory_gym/tests -q
lean proofs/MemoryPower.lean
lean proofs/GraphRevision.lean
```

## Re-run the archived configurations

Set `DEVICE=cpu` for a CPU-only rerun. The commands save to `audit-output/`. For an accelerator rerun, `--verify-cpu` checks results against CPU, including reevaluation of frozen accelerator-trained weights for the learned studies. Backend timestamps and runtimes will differ. A CPU-only run independently trains any learned weights.

```sh
export DEVICE=mps
export PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1

python -m memory_gym.experiments.memory_power --device "$DEVICE" --verify-cpu \
  --output audit-output/memory_power.json
python -m memory_gym.experiments.structure_discovery --device "$DEVICE" --verify-cpu \
  --output audit-output/structure_discovery.json
python -m memory_gym.experiments.review_controls --device "$DEVICE" --verify-cpu \
  --output audit-output/review_controls.json
python -m memory_gym.experiments.relational_routing --device "$DEVICE" --verify-cpu \
  --output audit-output/relational_routing.json
python -m memory_gym.experiments.graph_revision --device "$DEVICE" --verify-cpu \
  --seed-count 32 --batch-size 64 --output audit-output/graph_revision.json
python -m memory_gym.experiments.learned_routing --device "$DEVICE" --verify-cpu \
  --output audit-output/learned_routing.json
python -m memory_gym.experiments.continuous_routing --device "$DEVICE" --verify-cpu \
  --output audit-output/continuous_routing.json
python -m memory_gym.experiments.parity_workload --device "$DEVICE" --verify-cpu \
  --output audit-output/parity_workload.json
python -m memory_gym.experiments.regime_reactivation --device "$DEVICE" --verify-cpu \
  --output audit-output/regime_reactivation.json \
  --figure audit-output/regime_reactivation_tradeoff.svg
python -m memory_gym.experiments.relearning_study --device "$DEVICE" --verify-cpu \
  --output audit-output/relearning_study.json \
  --figure audit-output/relearning_cost_reversal.svg
```

Use each module’s `--help` for smaller configurations. For the v2 suite, run `memory-gym-bench --device cpu --quick --output-dir audit-output/v2`. The dashboard reads the checked-in v2 data by default.

## How to interpret the artifacts

- Physical payloads, logical read counts, named scratch tensors, and hardware timings measure different resources. Each report states which ones it measures.
- The v2 nominal quantization sweep uses float round-and-rescale and a data-dependent scale. The packed-capacity study uses integer tensor payloads. The v2 prediction bit scores are readout proxies.
- The graph-revision bound covers exact connectivity under idempotent set deletion and the stated finite state model. The independently erased shortcut fixture and the complete compiler with raw-edge deletion are separate interventions.
- The learned router imitates a deterministic jump-selection rule on a supplied relation bank. The packed component-parity reader is a separate end-to-end reference.
- In the regime-reactivation study, `CRP-BOCPD` is the unbounded causal Bayes filter ceiling, whereas `Slot Oracle` is a non-causal diagnostic given $t_2$ to separate eviction loss from routing lag. Per-history dynamic state bytes and shared static router weights are accounted separately.
- In the relearning-cost study, supplied-ID evaluation (`obs_g1` vs. `obs_g2`) isolates pure post-retrieval relearning cost against analytical Wishart posteriors, whereas hidden-transition causal evaluation exposes the identifiability–relearning duality where dropping high-$\lambda$ coordinates harms LLR slot addressing; physical `torch.float16` slots (`29 B/slot`) are verified via live `untyped_storage().nbytes()`.
