# MemoryGym Self-Review & Mathematical Audit Log (v1 → v2)

Before publishing MemoryGym, we conducted a first-principles referee-level audit of our own v1 codebase, experimental methodology, and claims. Every flaw identified below was real, verified directly in code, remediated in v2, and re-verified by 36 automated unit tests plus empirical re-execution.

---

## Audit Summary: Six Flaws Caught in v1 & How v2 Fixed Them

### 1. Continuous Entropy & Rate–Distortion Calibration Illusion
- **v1 Flaw:**
  1. Continuous Gaussian targets (whose true Shannon entropy is $+\infty$) were assigned an arbitrary finite cap `source_entropy_bits = N * value_bits`.
  2. `evaluate_episode` reported only uncalibrated $R(D) = \frac{1}{2}\log_2(\max(1, \operatorname{Var}(V)/\operatorname{MSE}))$. When `linear_attention` suffered variance inflation at $N=32$ ($\text{MSE} > \operatorname{Var}(V)$), it scored `0.0` bits despite retaining `59.9%` nearest-prototype accuracy.
  3. M1 and M3 ran with state sizes $B$ that were $10\times$–$680\times$ larger than $H(X)$, never probing the actual Shannon wall $B \approx H(X)$.
- **v2 Fix:**
  - `metrics.py` now reports **both** uncalibrated `recoverable_bits_rd` and scale-invariant linearly recoverable mutual information `recoverable_bits_mi` $= -\frac{1}{2}\sum_d \log_2(1 - r_d^2)$ (with finite-sample DoF debiasing). On M1 ($N=32$), this explicitly resolves the discrepancy for `linear_attention` (`RD = 0.0` bits vs. `MI = 160.1` bits).
  - Added `generate_m1_shannon_cliff` with exact discrete $b$-bit codewords ($H(V|K) = 256$ bits exact) and physically `int8`-quantized memory states swept across $B/H \in [0.25, 0.5, 1.0, 2.0, 4.0]$, empirically confirming $I(V;\hat{V}\mid K) \le \min(B, H)$ across all operators.

### 2. Key-Normalization Inconsistency on Non-Unit Keys in Delta Rules
- **v1 Flaw:** `DeltaRuleMemory.update` and `GatedDeltaRuleMemory.update` normalized write keys ($\hat{k}_t = k_t / \|k_t\|$) while `retrieve` used raw unnormalized queries ($M q$). Invisible on unit-norm M1/M5, this silently broke consistency on M4 where $\|x\| \neq 1$ and $x_{\text{ood}}$ is scaled by $1.8\times$.
- **v2 Fix:** Replaced asymmetric normalization with exact **unbiased NLMS** (`pred = M @ k`, `step = eta / (||k||^2 + eps)`, `M_new = M + step * (v - pred) k^T`), algebraically identical on unit keys and strictly consistent on arbitrary non-unit scales. Verified `< 5e-4` OOD MSE on $3\times$-scaled linear worlds.

### 3. Model–Task Circularity & Missing Ablations in Phase 04
- **v1 Flaw:** `StructuralEpisodicMemory` had an affine bias `[k; 1]` that fast-weight baselines lacked, and v1 included zero ablations separating bias, RLS whitening, Huber gating, and drift correction.
- **v2 Fix:**
  - Added `use_bias=True` controls (`linear_bias`, `delta_bias`, `gated_delta_rule` with bias) with honest `value_dim * (key_dim + 1)` state accounting.
  - Added explicit ablation flags (`use_huber`, `use_drift_correction`, `use_retrieval_gate`) and a **6-way Phase 04 Ablation Matrix** (`report.md` §4.2):
    - `rls_only` (`0` slots): OOD `0.0169`, Exception `0.2405` (proves RLS drives OOD generalization).
    - `rls_slots_no_huber`: OOD degrades $5.3\times$ to `0.1119` (proves Huber gating protects $W_t$).
    - `rls_huber_no_drift`: Exception MSE degrades $6.2\times$ to `0.0510` (proves drift correction is essential).
    - Full `structural_episodic`: Struct `0.0060`, Exception `0.0082`, OOD `0.0212`.

### 4. Hand-Crafted Period Harmonics in M3 Compression
- **v1 Flaw:** `_positional_fourier_keys` injected exact `period=4` harmonics into M3 keys and only evaluated seen positions $0 \dots L-1$—allowing linear operators to read out a pre-engineered Fourier basis rather than discovering periodicity.
- **v2 Fix:** Replaced harmonic cheat keys with regime-agnostic autoregressive previous-window symbol-history keys and added unseen **future-step extrapolation** (`future_extrap_acc` over $t = L \dots L+7$). Clean empirical ladder emerges honestly: `periodic` `100.0%` > `hierarchical` `67.2%` > `markov` `62.8%` > `uniform_random` `11.9%` (chance `12.5%`).

### 5. Track 2 Confounders: Dead Parameters & Position-Blind M5 Softmax
- **v1 Flaw:**
  1. `EndToEndMemoryModel` allocated an unused `key_encoder` (`1,196` zero-gradient parameters) for `TiedKVAttentionMemory`, giving it 25% fewer active parameters (`3,460` vs. `4,656`).
  2. `M5_memory_editing` gave Track 2 no write timestamps, conflating "position-blind attention cannot disambiguate duplicate keys" with "Transformers cannot edit."
  3. During v2 verification, `verifier` also caught `build_matched_e2e_model` skipping hidden-width adjustment for decoupled operators with internal parameters (`DecoupledEraseWriteMemory(learnable_erase=True)` had `+3.14%` mismatch).
- **v2 Fix:**
  - `EndToEndMemoryModel` omits `key_encoder` for tied-KV operators; `build_matched_e2e_model` matches **active gradient-receiving parameters** within `< 0.2%` across every operator (`4,656`–`4,658` blind; `4,744`–`4,752` timestamped), with 100% of active parameters verified to receive finite non-zero gradients.
  - Added `m5_e2e_timestamped` (`+t/T` control): position-blind `softmax_attention` (`67.0%`) loses to stateful `delta_rule` (`76.4%`) and `gated_delta_rule` (`77.1%`), whereas adding `t/T` lifts `softmax_attention` to `96.5%` and `decoupled_erase_write` to `95.1%`—cleanly isolating intrinsic state overwriting from positional recency.

### 6. Unrun M6 & Unmeasured Thesis Quantities
- **v1 Flaw:** M6 Compositional Memory was implemented but never benchmarked; we did not directly measure amortized query-time FLOPs vs. history length $T$ or the Information Bottleneck plane $(I(H; M), I(M; Y))$.
- **v2 Fix:**
  - Wired **M6 Multi-Hop Composition** (`hops=2` iterative readout: `online_ridge_regression` `100.0%`, `sparse_memory_moe` `98.3%` vs. `delta_rule` `65.4%`).
  - Added **Amortized Compute Scaling** ($T = 16 \to 256$: `144` FLOPs/query $O(1)$ compiled vs. `9,216` FLOPs/query $O(T)$ explicit softmax at $T=256$).
  - Added **Information Bottleneck Plane** ($I(H;M)$ vs. $I(M;Y)$) and **M8 Non-Stationary Rule Shift**.

---

## Remaining Open Failure Boundaries (Reported Honestly)

We intentionally keep these unsolved failure modes visible in [`memory_gym/results/report.md`](memory_gym/results/report.md) for external reviewers:

1. **Nonlinear OOD Extrapolation (`polynomial` & `periodic` worlds):** While `ttt_nonlinear_episodic` achieves the lowest `polynomial` OOD MSE (`0.9281`) and highest `polynomial` predictive IB bits (`31.5` bits), extrapolating a degree-2 Hermite polynomial from only 32 observations in 8D to $1.8\times$ OOD scale (where quadratic terms amplify $3.24\times$) remains fundamentally sample-limited for a small online MLP.
2. **Fixed Episodic Slot Saturation:** When unpredictable exceptions exceed the 8-slot residual buffer (`exception_frac = 0.50`, 16 exceptions), `structural_episodic` exception MSE rises predictably (`0.1083`), reflecting a true physical capacity boundary.
3. **Position-Blind High Variance in Learned `decoupled_erase_write`:** Without timestamps on Track 2 M5, `decoupled_erase_write` exhibits high cross-seed variance (`59.0% ± 33.9%`), which collapses to `95.1% ± 3.4%` once temporal context is supplied.
4. **MPS Small-Batch Kernel-Launch Overhead:** On tiny default toy dimensions (`batch_size=8, d=8..16`), Python-looped recurrences run faster on CPU than Apple Silicon MPS due to per-step Metal kernel launch latency, though all 14 operators achieve `< 1e-4` numerical parity on MPS and accelerate cleanly at larger batch/dimension scales.
