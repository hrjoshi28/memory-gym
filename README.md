# MemoryGym — A Laboratory for Differentiable Memory and Learning

> **Core Thesis:** *Intelligence is not merely the ability to retrieve relevant information from memory. It is the ability to transform the organization of past experiences such that future computations become simpler, cheaper, and more generalizable.*

**MemoryGym** is a self-contained, deterministic PyTorch laboratory and interactive visual apparatus for studying differentiable memory mechanisms from first principles—isolating geometry, information-theoretic capacity limits, editing plasticity, multi-hop composition, non-stationary rule shifts, and structural-to-episodic consolidation.

The saved v2 [report](memory_gym/results/report.md) and [benchmark data](memory_gym/results/benchmark_results.json) use explicit per-episode seeds and synthetic inputs. The runner supports CPU, Apple Silicon (`mps`), NVIDIA/ROCm (`cuda`), and Intel (`xpu`). See the later studies for their backend checks.

---

## Audit the research

Start with the [research index and reproduction guide](docs/research/README.md). It maps each study to its claim, proof or implementation, saved measurements, and a CPU or Apple MPS rerun. Generated outputs go to `audit-output/`.

## Why This Repo Exists (For External Reviewers & Auditors)

Rather than claiming superiority from opaque perplexity numbers on billion-parameter LLMs, MemoryGym enforces four scientific standards:

1. **Exact Numerical Theorem Verification (Phase 02):** 6 foundational mathematical theorems of associative memory are verified to machine precision (`1e-15`–`1e-17`) before running empirical sweeps.
2. **Two-Track Separation (Phase 03):** **Track 1 (Ideal Preconstructed K/V)** isolates the memory operators. **Track 2 (Learned End-to-End PyTorch Encoders/Decoders)** covers M1 associative recall and M5 editing using matched active parameter budgets and training step counts.
3. **Accounting & Information-Theoretic Proxies:** v2 reports operator state sizes and correlation-derived or error-derived bit proxies for continuous tasks. Its quantized diagnostic uses float round-and-rescale. The [packed capacity study](docs/research/MEMORY_POWER.md) checks physical byte budgets with integer tensor payloads.
4. **Transparent Self-Audit ([`AUDIT.md`](AUDIT.md)):** We document six genuine mathematical and experimental flaws caught during our own referee-level audit of v1, how each was fixed in v2, and the exact failure boundaries (such as nonlinear degree-2 polynomial OOD extrapolation and finite episodic slot saturation) that remain open.

---

## Headline Empirical Findings (v2 Audited Suite)

Full multi-seed tables (`mean ± std`, 5 seeds Track 1/Phase 04/05, 3 seeds Track 2, runtime **26.4s** on CPU) are in [`memory_gym/results/report.md`](memory_gym/results/report.md).

| Finding | Controlled Experiment | Key Measured Numbers |
| :--- | :--- | :--- |
| **1. Geometry Whitening Breaks the Correlated-Key Wall** | M1 Correlation Sweep ($\rho = 0.90$, $N=16, d=16$) | `online_ridge_regression`: **99.8%**, `decoupled_erase_write` (EDA): **98.6%** vs. `softmax_attention`: 13.9%, `delta_rule`: 6.2% |
| **2. Decoupled Erase–Write Eliminates Correlated Collateral Damage** | M5 Memory Editing ($N=16$, 8 edits) | `decoupled_erase_write`: **100.0%** edited (`0.0006` MSE) & **98.4%** untouched (`0.0085` MSE) vs. `delta_rule`: 88.8% / 48.8% |
| **3. Intrinsic State Overwriting vs. Positional Attention** | Track 2 M5 Blind vs. Timestamped (`+t/T`, active params matched `<0.2%`) | Position-blind: `delta_rule` (**76.4%**) & `gated_delta_rule` (**77.1%**) beat `softmax_attention` (67.0%). Adding `t/T`: `softmax_attention` jumps **67.0% → 96.5%**, `decoupled_erase_write` **59.0% → 95.1%** |
| **4. Correlation and Error Bit Proxies Diverge** | M1 Capacity ($N=32, d=16$) | `linear_attention` gets 59.9% nearest-prototype acc and `0.0` uncalibrated R(D) bits (variance blowup), yet retains **160.1** correlation-derived proxy bits |
| **5. Quantized Capacity Diagnostic** | M1 Discrete Quantized ($H=256$ bits, float round-and-rescale) | The suite compares reported estimates with nominal budgets across $B/H \in [0.25, 4.0]$. Physical packing is tested in the later capacity study. |
| **6. 6-Way Ablation Isolates Structural + Episodic Consolidation** | M4 `linear_with_exceptions` (25% exceptions, $N=32, d=8$) | `rls_only`: OOD **0.0169**, Exc 0.2405; removing Huber: OOD degrades **5.3×** (`0.1119`); removing drift fix: Exc degrades **6.2×** (`0.0510`); Full `structural_episodic`: Struct `0.0060`, Exc **`0.0082`**, OOD **`0.0212`** (`1.10 KB`) |
| **7. Compiled Rules Reduce Estimated Query FLOPs** | Amortized Compute Scaling ($T = 16 \to 256$) | At $T=256$: `softmax_attention` reports **9,216 FLOPs/query** (`16 KB`, OOD `0.1611`) vs. compiled `online_ridge_regression`/`delta_bias` at **144 FLOPs/query** (`0.0000` OOD) |
| **8. Prediction Bit Proxies & Nonlinear Frontier** | M4 seen and unseen prediction proxies | On `linear_with_exceptions`, the unseen bit proxy is **384.0** for `structural_episodic` and **62.4** for `softmax_attention`. On polynomial OOD, `ttt_nonlinear_episodic` reports MSE `0.9281` and an unseen proxy of `31.5`. |
| **9. Non-Stationary Rule-Shift Plasticity** | M8 Mid-Stream Orthogonal Rule Shift ($f_{z_1} \to f_{z_2}$) | `online_ridge_forgetting` achieves **`0.0139`** new-rule OOD MSE (**49.1×** adaptation ratio) vs. `softmax_attention` `0.3414` (`1.09×`) |

---

## Architecture & Taxonomy

MemoryGym implements the unified 5-operation memory interface `(Representation, Update U, Access A, Readout R, Integration I)` plus iterative multi-hop readout (`retrieve_multihop`) in [`memory_gym/core.py`](memory_gym/core.py):

### Memory Operators ([`memory_gym/operators/`](memory_gym/operators/))
- **Attention Family:** `SoftmaxAttentionMemory` (unbounded & bounded FIFO), `TiedKVAttentionMemory` (auto-associative $K=V$, softmax & linear)
- **Fast-Weight Family:** `LinearAttentionMemory`, `DeltaRuleMemory` (unbiased NLMS + optional bias), `GatedDeltaRuleMemory`
- **Phase 04 Consolidation:** `StructuralEpisodicMemory` (RLS or Delta structural rule + Huber outlier gate + drift-corrected episodic residual slots + cosine-gated readout, with full ablation switches)
- **Phase 05 Frontier Operators ([`phase05.py`](memory_gym/operators/phase05.py)):**
  - `OnlineRidgeRegressionMemory` (exact online Test-Time Ridge Regression $VK^\top(KK^\top+\lambda I)^{-1}$ with optional exponential forgetting $\gamma$)
  - `DecoupledEraseWriteMemory` (Survey Sec. 5.1 EDA — decoupled geometry-whitened erase & write addresses)
  - `MultiTimescaleSSMMemory` (Survey Sec. 6 — log-spaced multi-timescale retention bank)
  - `TTTNonlinearEpisodicMemory` (Survey Level 4 — vectorized manual-backprop fast-weight residual MLP + Huber loss + nonlinear drift-corrected episodic slots)
  - `SparseMemoryMoE` (Survey Level 3 — sparse-write / sparse-read hybrid routing across Lookup, RLS, and SSM substrates)
- **Track 2 Wrapper:** `EndToEndMemoryModel` & `build_matched_e2e_model` (strictly matches active gradient-receiving parameters across tied and decoupled operators)

### Procedural Memory Abilities ([`memory_gym/tasks/`](memory_gym/tasks/))
- **M1** Associative Recall / MQAR (capacity, key correlation $\rho$, and discrete quantization diagnostics)
- **M2** Auto-Associative Pattern Completion (masking + Gaussian noise denoising)
- **M3** Honest Compression & Future Extrapolation (`periodic`, `hierarchical`, `markov`, `uniform_random` using regime-agnostic autoregressive context keys)
- **M4** Latent-World Structural Abstraction (`linear`, `low_rank`, `polynomial`, `periodic`, `linear_with_exceptions`)
- **M5** Dynamic Memory Editing (position-blind and timestamped `+t/T` controls)
- **M6** Multi-Hop Compositional Memory ($A \to B, B \to C \implies A \to C$)
- **M7** Temporal Retention Under Distractors (`early`, `mid`, `recent` lag buckets)
- **M8** Non-Stationary Rule-Shift Plasticity ($f_{z_1} \to f_{z_2}$ mid-stream)

---

## Quickstart & Reproducibility

```bash
# 1. Install (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Run the verification and scientific audit test suite
python -m unittest discover -s memory_gym/tests -v

# 3. Reproduce the full multi-seed benchmark suite (~26s on CPU; ~4s with --quick)
python -m memory_gym.experiments.run_all --device cpu --output-dir audit-output/v2
# Or target Apple Silicon MPS / NVIDIA CUDA / auto-detect:
python -m memory_gym.experiments.run_all --device auto --output-dir audit-output/v2
python -m memory_gym.experiments.run_all --device mps --output-dir audit-output/v2
python -m memory_gym.experiments.run_all --device cuda:0 --output-dir audit-output/v2

# 4. Launch the 100% offline Interactive Web Laboratory (http://127.0.0.1:8765)
uvicorn memory_gym.web.server:app --host 127.0.0.1 --port 8765
```

### Interactive Web Laboratory (5 Tabs, Zero External CDNs)
- **Tab 01 — Interactive Math Labs:** 6 live browser-computed SVG instruments (Programmable DAX/BLIK/ZORP Associative Memory, Tied vs. Decoupled $90^\circ$ Rotation Geometry, Shannon Capacity & Rate–Distortion $R(D)$, Additive vs. Delta Rewriting, Directional Erase Projection, and Dynamical SSM Half-Life).
- **Tab 02 — Theory Proofs & Verification:** Scoreboard of all 6/6 exact numerical theorems.
- **Tab 03 — Capacity & Failure Boundaries:** M1 capacity (MI vs. R(D)), $\rho$-correlation, M5 editing, M3 honest extrapolation, M2/M7, and Track 1 vs. Track 2 active-param-matched comparisons.
- **Tab 04 — Pareto Frontier & Structural+Episodic:** Log/Linear Y-scale Pareto frontier scatter, exception fraction sweep, and affine vs. nonlinear world comparison.
- **Tab 05 — Phase 05 Frontiers, Ablations & Thesis:** 6-way ablation matrix, Nominal quantization sweep, nonlinear TTT & M8 Rule Shift, $O(T)$ vs. $O(1)$ Amortized Compute Scaling, seen and unseen prediction proxies, M6 2-Hop Composition, and M5 Timestamped Control.

---

## Repository Structure

```text
memory-gym/
├── README.md                  # Overview, findings, reproducible quickstart
├── THEORY.md                  # Mathematical derivations & unified 5-op theory
├── AUDIT.md                   # v1 to v2 audit log
├── docs/research/             # Study reports and reproducibility guide
├── proofs/                    # Lean formalizations
├── pyproject.toml             # Package metadata & dependencies
├── LICENSE                    # MIT License
└── memory_gym/
    ├── core.py                # 5-op MemoryOperator ABC, MemoryCost, Episode
    ├── device.py              # Generic cuda / mps / xpu / cpu backend layer
    ├── operators/             # Attention, fast weights, Structural+Episodic, Phase 05, E2E, theory checks
    ├── tasks/                 # Procedural M1-M8 generators & information-theoretic metrics
    ├── experiments/           # Deterministic multi-seed runner & CLI report generator
    ├── results/               # Saved v2 results and research snapshots
    ├── web/                   # 100% offline FastAPI + HTML/CSS/SVG Interactive Laboratory
    └── tests/                 # Verification of operators, tasks, devices, pipeline, and web
```

---

## Key References Inspiring MemoryGym

- Ramsauer et al. (2020), *Hopfield Networks is All You Need*
- Olsson et al. (2022), *In-Context Learning and Induction Heads*
- von Oswald et al. (2023), *Transformers Learn In-Context by Gradient Descent*
- Arora et al. (2024), *Zoology: Measuring and Improving Recall in Efficient Language Models*
- Poli et al. (2024), *Mechanistic Design and Scaling of Hybrid Architectures (MAD)*
- Sun et al. (2024), *Learning to (Learn at Test Time): RNNs with Expressive Hidden States*
- Behrouz et al. (2025), *Titans: Learning to Memorize at Test Time*
- Wang, Shi & Fox (2026), *Test-Time Regression: A Unifying Framework for Designing Sequence Models with Associative Memory*
- Tan et al. (2026), *The Evolution of Attention — Towards a General Architecture of Memory*
