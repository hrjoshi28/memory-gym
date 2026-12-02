# MemoryGym research and reproduction guide

These studies ask which facts a memory must preserve, how a reader can access them, and what an edit can make relevant again. Each study specifies its source of evidence, query workload, and resource accounting. The older v2 lab and its saved measurements are available in the [repository overview](../../README.md).

| Study | What to inspect | Code | Archived result |
| --- | --- | --- | --- |
| [Memory power](MEMORY_POWER.md) | Exact state, physical packing, and refitting from the same records | [Runner](../../memory_gym/experiments/memory_power.py) · [Lean](../../proofs/MemoryPower.lean) | [MPS](../../memory_gym/results/memory_power_mps.json) |
| [Structure discovery](STRUCTURE_DISCOVERY.md) | A learned family selector, stronger robust baselines, and deferred commitment | [Runner](../../memory_gym/experiments/structure_discovery.py) | [MPS](../../memory_gym/results/structure_discovery_mps.json) |
| [Review controls](REVIEW_CONTROLS.md) | Commitment timing, covariance packing, corruption-aware inference, and order and return tests | [Runner](../../memory_gym/experiments/review_controls.py) | [MPS](../../memory_gym/results/review_controls_mps.json) |
| [Relational routing](RELATIONAL_ROUTING.md) | Locality, shortcut reach, and erased-edge controls | [Runner](../../memory_gym/experiments/relational_routing.py) | [MPS](../../memory_gym/results/relational_routing_mps.json) |
| [Revision and learned routing](REVISION_AND_ROUTING.md) | Sparse-deletion lower bound, shared-store routing, and a packed component-parity baseline | [Revision](../../memory_gym/experiments/graph_revision.py) · [Routing](../../memory_gym/experiments/learned_routing.py) · [Lean](../../proofs/GraphRevision.lean) | [Revision MPS](../../memory_gym/results/graph_revision_mps.json) · [Routing MPS](../../memory_gym/results/learned_routing_mps.json) |
| [Parity workloads](PARITY_WORKLOAD.md) | Exact reads with deletions, reinsertion, and changes in edit/read order | [Runner](../../memory_gym/experiments/parity_workload.py) | [MPS](../../memory_gym/results/parity_workload_mps.json) |

## Run the checks

Run from a source checkout. The archived research runs used Apple Silicon, Python 3.13.17, PyTorch 2.15.0, and NumPy 2.5.5. Their JSON metadata records the backend, seed configuration where applicable, and CPU checks. The Lean files use only Std. [Pinned Lean version](../../lean-toolchain)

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
python -m memory_gym.experiments.parity_workload --device "$DEVICE" --verify-cpu \
  --output audit-output/parity_workload.json
```

Use each module’s `--help` for smaller configurations. For the v2 suite, run `memory-gym-bench --device cpu --quick --output-dir audit-output/v2`. The dashboard reads the checked-in v2 data by default.

## How to interpret the artifacts

- Physical payloads, logical read counts, named scratch tensors, and hardware timings measure different resources. Each report states which ones it measures.
- The v2 nominal quantization sweep uses float round-and-rescale and a data-dependent scale. The packed-capacity study uses integer tensor payloads. The v2 prediction bit scores are readout proxies.
- The graph-revision bound covers exact connectivity under idempotent set deletion and the stated finite state model. The independently erased shortcut fixture and the complete compiler with raw-edge deletion are separate interventions.
- The learned router imitates a deterministic jump-selection rule on a supplied relation bank. The packed component-parity reader is a separate end-to-end reference.
