# MemoryGym v2 Empirical Benchmark Report

- **Generated:** `2026-12-01T20:00:52Z`  
- **Environment:** Python `3.13.17`, PyTorch `2.15.0` on `cpu` (CPU (arm))  
- **Seeds:** Track 1 / Phase 04 / Phase 05 = `[0, 1, 2, 3, 4]`, Track 2 = `[0, 1, 2]`  
- **Total Runtime:** `26.37s`

## 1. Phase 02 — Mathematical Theory Verification

All **6/6** foundational differentiable-memory theorems verified numerically:

| Check | Status | Summary |
| :--- | :---: | :--- |
| `programmable_associative_memory` | **PASS** | Fixed SoftmaxAttentionMemory (beta=6.0) maps DAX->Apple in Context A (max L2 err=0.00740) and DAX->Mango in Context B (max L2 err=0.00740); output shift=1.7192 with zero weight updates. |
| `tied_vs_decoupled_rotation` | **PASS** | Tied K=V forms symmetric PSD M (min eig=1.000, ||M-R||_F=2.0000 >= sqrt(2)); Decoupled K,V recovers exact 90-deg rotation R (||M-R||_F=0.00e+00, query err=0.00e+00). |
| `softmax_potential_and_jacobian` | **PASS** | Tied softmax matches grad Phi(q) (err=5.82e-17) with symmetric PSD Jacobian beta*Cov(k,k) (err=1.17e-15, min eig=0.0162); Decoupled Jacobian matches beta*Cov(v,k) (err=6.65e-16) and is non-symmetric (||J-J^T||_F=1.9875). |
| `linear_attention_is_gd` | **PASS** | LinearAttentionMemory (eta=0.25) is algebraically identical to 1-step GD from W_0=0 on squared error (||W_1 - M||_F=5.11e-16, ||Y_GD - Y_lin||_F=1.32e-15). |
| `additive_vs_delta_rewriting` | **PASS** | Unit-key overwrite L2 error: Additive=2.0000 vs DeltaRule=0.00e+00. Across rho in [0.0, 0.25, 0.5, 0.75, 0.9], DeltaRule keeps edited error ~0.0 while untouched interference rises monotonically from 0.00e+00 (rho=0) to 1.3428 (rho=0.9). |
| `ridge_regression_whitening` | **PASS** | On 8 equicorrelated keys (rho=0.85, d=8): Hebbian VK^T suffers severe crosstalk (mean L2 err=1.8103, max=2.2525), while Test-Time Ridge Regression (lambda=0.0001) whitens the Gram matrix to max L2 err=7.33e-04 (online RLS match=9.71e-15). |

## 2. Phase 03A — Audited Track 1 Ideal-KV Failure Boundaries

### 2.1 M1 Associative Capacity Sweep ($d_k = d_v = 16$) — Scale-Invariant MI vs. Uncalibrated R(D)

| Operator | $N=4$ Acc | $N=8$ Acc | $N=16$ Acc | $N=32$ Acc | $N=64$ Acc | $N=128$ Acc | Bits (MI / RD) @ $N=32$ | State @ $N=32$ | $\eta_{\text{MI}}$ @ $N=32$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `softmax_attention` | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 1024.0 / 1024.0 | 4.00 KB | 0.0312 |
| `softmax_bounded` | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 50.2% ± 0.3% | 25.3% ± 0.2% | 12.7% ± 0.1% | 164.9 / 134.8 | 2.00 KB | 0.0101 |
| `tied_kv_attention` | 33.1% ± 10.9% | 14.7% ± 4.0% | 7.8% ± 1.6% | 3.4% ± 0.7% | 1.4% ± 0.5% | 0.7% ± 0.2% | 0.6 / 0.0 | 2.00 KB | 0.0000 |
| `linear_attention` | 100.0% ± 0.0% | 97.5% ± 0.8% | 87.3% ± 0.9% | 59.9% ± 2.2% | 27.5% ± 1.2% | 10.8% ± 0.7% | 160.1 / 0.0 | 1.00 KB | 0.0195 |
| `delta_rule` | 98.8% ± 2.5% | 92.5% ± 2.5% | 70.2% ± 2.6% | 40.2% ± 1.2% | 17.4% ± 0.5% | 8.0% ± 0.4% | 93.5 / 10.8 | 1.00 KB | 0.0114 |
| `gated_delta_rule` | 98.1% ± 2.5% | 88.1% ± 4.5% | 55.6% ± 3.3% | 28.3% ± 2.1% | 13.4% ± 0.6% | 6.0% ± 0.2% | 68.3 / 34.7 | 1.00 KB | 0.0083 |
| `structural_episodic` | 100.0% ± 0.0% | 100.0% ± 0.0% | 99.5% ± 0.4% | 71.9% ± 4.5% | 30.3% ± 1.0% | 12.1% ± 0.4% | 433.2 / 417.1 | 3.19 KB | 0.0166 |

**Calibration-Illusion Audit:** At $N=32$, additive `linear_attention` has uncalibrated rate-distortion `recoverable_bits_rd = 0.0` bits (zero due to variance inflation), yet scale-invariant linearly recoverable mutual information `recoverable_bits_mi = 160.1` bits (matching its `59.9%` nearest-prototype recall). Reporting both bounds eliminates scale artifacts.

### 2.2 Nominal Quantization Sweep ($H(V|K) = 256$ bits)

| Operator | $B/H=0.25$ ($I/H$) | $B/H=0.5$ ($I/H$) | $B/H=1$ ($I/H$) | $B/H=2$ ($I/H$) | $B/H=4$ ($I/H$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `softmax_bounded` | 5.9% ± 0.1% | 13.0% ± 1.7% | 12.3% ± 3.0% | 9.9% ± 1.6% | 91.8% ± 2.4% |
| `linear_attention` | 0.0% ± 0.0% | 0.2% ± 0.1% | 0.2% ± 0.1% | 1.8% ± 0.4% | 3.5% ± 0.6% |
| `delta_rule` | 0.0% ± 0.0% | 4.1% ± 1.4% | 5.1% ± 0.6% | 8.0% ± 0.7% | 14.5% ± 3.1% |
| `gated_delta_rule` | 0.1% ± 0.2% | 4.3% ± 0.4% | 5.7% ± 0.5% | 7.2% ± 0.5% | 11.5% ± 2.7% |
| `online_ridge_regression` | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.2% ± 0.1% | 0.3% ± 0.1% | 37.4% ± 7.9% |

The sweep rounds and rescales floating-point states on an adaptive grid. The nominal budget omits the state-dependent scale, and key and value dimensions vary. The later packed-capacity study checks physical byte budgets.

### 2.3 M1 Key Correlation Stress Test ($N=16, d=16$) — Ridge Whitening & Decoupled Erase

| Operator | $\rho=0.0$ Acc | $\rho=0.25$ Acc | $\rho=0.5$ Acc | $\rho=0.75$ Acc | $\rho=0.9$ Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `softmax_attention` | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 86.7% ± 4.2% | 13.9% ± 2.9% |
| `tied_kv_attention` | 5.8% ± 1.2% | 6.4% ± 0.6% | 6.9% ± 2.9% | 6.4% ± 1.7% | 7.2% ± 0.6% |
| `linear_attention` | 85.5% ± 3.5% | 63.6% ± 2.7% | 25.0% ± 1.0% | 11.4% ± 1.3% | 7.7% ± 1.0% |
| `delta_rule` | 68.6% ± 1.7% | 60.3% ± 2.5% | 30.6% ± 4.1% | 8.0% ± 0.8% | 6.2% ± 0.0% |
| `gated_delta_rule` | 56.4% ± 3.2% | 45.3% ± 1.6% | 21.4% ± 2.3% | 6.6% ± 0.6% | 6.2% ± 0.0% |
| `online_ridge_regression` | 99.8% ± 0.3% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 99.8% ± 0.3% |
| `decoupled_erase_write` | 99.8% ± 0.3% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 98.6% ± 0.6% |

### 2.4 M5 Memory Editing — Plasticity vs. Untouched Interference ($N=16, d=16$)

Representative slice at `num_edits = 8` (out of 16 keys):

| Operator | Edited Acc | Edited MSE | Untouched Acc | Untouched MSE | State |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `softmax_attention` | 94.4% ± 4.0% | 0.0314 ± 0.0011 | 100.0% ± 0.0% | 0.0000 ± 0.0000 | 3.00 KB |
| `linear_attention` | 69.4% ± 6.9% | 0.1456 ± 0.0098 | 82.8% ± 2.8% | 0.0846 ± 0.0065 | 1.00 KB |
| `delta_rule` | 88.8% ± 4.2% | 0.0224 ± 0.0009 | 48.8% ± 7.8% | 0.0570 ± 0.0032 | 1.00 KB |
| `gated_delta_rule` | 84.4% ± 4.9% | 0.0208 ± 0.0009 | 25.3% ± 6.9% | 0.0600 ± 0.0032 | 1.00 KB |
| `decoupled_erase_write` | 100.0% ± 0.0% | 0.0006 ± 0.0001 | 98.4% ± 1.7% | 0.0085 ± 0.0012 | 2.00 KB |
| `structural_episodic` | 98.4% ± 1.7% | 0.0074 ± 0.0008 | 97.8% ± 1.2% | 0.0102 ± 0.0012 | 3.19 KB |

### 2.5 M3 Honest Compression & Future Extrapolation (Autoregressive Context-Window Keys)

| Regime | $H(X)$ (bits) | Operator | Seen Acc | Future Extrap Acc | Recov. Bits | $\eta_{\text{MI}}$ | State |
| :--- | ---: | :--- | :---: | :---: | :---: | ---: | ---: |
| `periodic` | 12.00 | `softmax_attention` | 100.0% ± 0.0% | 100.0% ± 0.0% | 12.00 ± 0.00 | 0.0004 | 4.00 KB |
|  |  | `softmax_bounded` | 97.0% ± 0.4% | 100.0% ± 0.0% | 11.07 ± 0.10 | 0.0007 | 2.00 KB |
|  |  | `linear_attention` | 95.1% ± 3.2% | 97.5% ± 3.6% | 10.52 ± 0.88 | 0.0013 | 1.00 KB |
|  |  | `delta_rule` | 98.3% ± 0.4% | 100.0% ± 0.0% | 11.43 ± 0.11 | 0.0014 | 1.00 KB |
|  |  | `gated_delta_rule` | 95.8% ± 2.2% | 98.8% ± 2.5% | 10.73 ± 0.64 | 0.0013 | 1.00 KB |
|  |  | `online_ridge_regression` | 100.0% ± 0.0% | 100.0% ± 0.0% | 12.00 ± 0.00 | 0.0007 | 2.00 KB |
|  |  | `structural_episodic` | 100.0% ± 0.0% | 100.0% ± 0.0% | 12.00 ± 0.00 | 0.0006 | 2.59 KB |
| `hierarchical` | 16.00 | `softmax_attention` | 92.2% ± 0.8% | 67.2% ± 6.8% | 11.14 ± 0.27 | 0.0003 | 4.00 KB |
|  |  | `softmax_bounded` | 72.6% ± 2.7% | 49.4% ± 6.1% | 6.38 ± 0.52 | 0.0004 | 2.00 KB |
|  |  | `linear_attention` | 65.9% ± 4.1% | 42.2% ± 5.2% | 5.07 ± 0.68 | 0.0006 | 1.00 KB |
|  |  | `delta_rule` | 61.4% ± 5.2% | 42.8% ± 6.1% | 4.46 ± 0.83 | 0.0005 | 1.00 KB |
|  |  | `gated_delta_rule` | 52.8% ± 4.2% | 38.8% ± 5.2% | 3.21 ± 0.61 | 0.0004 | 1.00 KB |
|  |  | `online_ridge_regression` | 88.4% ± 2.3% | 60.9% ± 10.7% | 9.96 ± 0.85 | 0.0006 | 2.00 KB |
|  |  | `structural_episodic` | 88.0% ± 1.4% | 61.3% ± 10.5% | 9.86 ± 0.67 | 0.0004 | 3.19 KB |
| `markov` | 34.96 | `softmax_attention` | 92.6% ± 0.7% | 61.9% ± 3.2% | 23.85 ± 0.41 | 0.0007 | 4.00 KB |
|  |  | `softmax_bounded` | 67.2% ± 3.9% | 58.1% ± 6.4% | 12.84 ± 1.65 | 0.0008 | 2.00 KB |
|  |  | `linear_attention` | 80.2% ± 2.1% | 62.5% ± 5.2% | 18.22 ± 0.91 | 0.0022 | 1.00 KB |
|  |  | `delta_rule` | 44.1% ± 7.3% | 53.4% ± 7.8% | 5.76 ± 1.53 | 0.0007 | 1.00 KB |
|  |  | `gated_delta_rule` | 38.4% ± 8.3% | 56.2% ± 9.2% | 4.67 ± 1.80 | 0.0006 | 1.00 KB |
|  |  | `online_ridge_regression` | 92.3% ± 0.5% | 62.8% ± 5.7% | 23.86 ± 0.63 | 0.0015 | 2.00 KB |
|  |  | `structural_episodic` | 57.8% ± 7.3% | 55.6% ± 6.7% | 9.68 ± 2.35 | 0.0004 | 3.19 KB |
| `uniform_random` | 96.00 | `softmax_attention` | 99.9% ± 0.2% | 11.9% ± 4.4% | 58.58 ± 1.46 | 0.0018 | 4.00 KB |
|  |  | `softmax_bounded` | 56.6% ± 1.1% | 8.8% ± 3.6% | 16.54 ± 1.18 | 0.0010 | 2.00 KB |
|  |  | `linear_attention` | 58.8% ± 1.3% | 10.6% ± 2.1% | 18.32 ± 1.03 | 0.0022 | 1.00 KB |
|  |  | `delta_rule` | 43.8% ± 1.0% | 12.2% ± 3.8% | 9.29 ± 0.96 | 0.0011 | 1.00 KB |
|  |  | `gated_delta_rule` | 36.0% ± 1.1% | 14.1% ± 5.3% | 5.78 ± 0.50 | 0.0007 | 1.00 KB |
|  |  | `online_ridge_regression` | 83.2% ± 2.1% | 10.9% ± 4.0% | 39.30 ± 2.59 | 0.0024 | 2.00 KB |
|  |  | `structural_episodic` | 88.5% ± 1.5% | 11.6% ± 2.7% | 45.01 ± 1.94 | 0.0017 | 3.19 KB |

### 2.6 M2 Pattern Completion, M7 Temporal Retention & M6 Multi-Hop Composition

**M2 Pattern Completion (Cosine Similarity across noise $\sigma$):**

| Operator | $\sigma=0.0$ Cos | $\sigma=0.15$ Cos | $\sigma=0.35$ Cos | $\sigma=0.6$ Cos | State |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `tied_kv_attention` | 0.996 ± 0.002 | 0.935 ± 0.017 | 0.708 ± 0.012 | 0.486 ± 0.034 | 768 B |
| `softmax_attention` | 0.996 ± 0.002 | 0.935 ± 0.017 | 0.708 ± 0.012 | 0.486 ± 0.034 | 1.50 KB |
| `linear_attention` | 0.866 ± 0.006 | 0.789 ± 0.014 | 0.572 ± 0.019 | 0.412 ± 0.032 | 1.00 KB |
| `delta_rule` | 0.874 ± 0.003 | 0.777 ± 0.014 | 0.535 ± 0.019 | 0.392 ± 0.022 | 1.00 KB |

**M7 Temporal Retention at `num_distractors = 48` ($N_{\text{targets}}=8$):**

| Operator | Early Acc | Mid Acc | Recent Acc | Overall Acc | Cosine | State |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `softmax_attention` | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 100.0% ± 0.0% | 1.000 ± 0.000 | 7.00 KB |
| `softmax_bounded` | 3.8% ± 3.1% | 9.2% ± 4.9% | 69.2% ± 3.3% | 30.3% ± 2.3% | 0.245 ± 0.027 | 2.00 KB |
| `linear_attention` | 67.5% ± 12.1% | 72.5% ± 8.6% | 68.3% ± 3.3% | 69.7% ± 4.5% | 0.474 ± 0.032 | 1.00 KB |
| `delta_rule` | 15.0% ± 8.5% | 10.0% ± 5.0% | 76.7% ± 7.3% | 36.2% ± 5.0% | 0.307 ± 0.019 | 1.00 KB |
| `gated_delta_rule` | 10.0% ± 8.5% | 11.7% ± 7.2% | 62.5% ± 3.7% | 30.3% ± 3.6% | 0.259 ± 0.015 | 1.00 KB |
| `multi_timescale_ssm` | 16.2% ± 6.4% | 22.5% ± 8.6% | 79.2% ± 6.5% | 42.2% ± 2.4% | 0.371 ± 0.024 | 4.00 KB |

**M6 Compositional Multi-Hop Recall (1-Hop $A\to B, B\to C$ vs. 2-Hop $A\to C$):**

| Operator | 1-Hop Acc | 2-Hop Acc | 2-Hop MSE | State |
| :--- | :---: | :---: | :---: | ---: |
| `softmax_attention` | 100.0% ± 0.0% | 100.0% ± 0.0% | 0.0000 ± 0.0000 | 1.50 KB |
| `linear_attention` | 95.8% ± 2.6% | 82.5% ± 2.8% | 0.0541 ± 0.0019 | 1.00 KB |
| `delta_rule` | 82.9% ± 4.2% | 65.4% ± 7.3% | 0.0428 ± 0.0043 | 1.00 KB |
| `online_ridge_regression` | 100.0% ± 0.0% | 100.0% ± 0.0% | 0.0011 ± 0.0009 | 2.00 KB |
| `sparse_memory_moe` | 99.6% ± 0.8% | 98.3% ± 1.6% | 0.0078 ± 0.0011 | 6.20 KB |

## 3. Phase 03B — Audited Track 2 Learned End-to-End Comparison

All operators use `build_matched_e2e_model(...)` so **active gradient-receiving parameters** are tightly matched (removing the dead `key_encoder` confounder for `tied_kv_attention`), trained for identical Adam steps.

### M1 Associative Recall ($d=12, N=8$)

| Operator | Active Params | Hidden | Steps | State | Track 1 `recall_acc` | Track 2 `recall_acc` | Track 2 MSE |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `softmax_attention` | 4,656 | 32 | 200 | 768 B | 100.0% | 99.7% ± 0.4% | 0.0061 ± 0.0022 |
| `tied_kv_attention` | 4,656 | 44 | 200 | 384 B | 11.3% | 68.9% ± 1.3% | 0.0464 ± 0.0012 |
| `linear_attention` | 4,656 | 32 | 200 | 576 B | 92.7% | 72.8% ± 5.1% | 0.0415 ± 0.0020 |
| `delta_rule` | 4,656 | 32 | 200 | 576 B | 82.9% | 64.7% ± 2.2% | 0.0489 ± 0.0015 |
| `gated_delta_rule` | 4,656 | 32 | 200 | 576 B | 77.7% | 59.4% ± 3.6% | 0.0508 ± 0.0023 |

### M5 Memory Editing — Position-Blind ($d=12, N=8, 3$ edits)

| Operator | Active Params | Hidden | Steps | State | Track 1 `edited_acc` | Track 2 `edited_acc` | Track 2 MSE |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `softmax_attention` | 4,656 | 32 | 200 | 1.03 KB | 91.3% | 67.0% ± 2.6% | 0.0303 ± 0.0014 |
| `tied_kv_attention` | 4,656 | 44 | 200 | 528 B | 12.8% | 33.7% ± 5.1% | 0.0604 ± 0.0024 |
| `linear_attention` | 4,656 | 32 | 200 | 576 B | 80.6% | 31.9% ± 4.4% | 0.0613 ± 0.0028 |
| `delta_rule` | 4,656 | 32 | 200 | 576 B | 96.5% | 76.4% ± 7.6% | 0.0503 ± 0.0011 |
| `gated_delta_rule` | 4,656 | 32 | 200 | 576 B | 95.5% | 77.1% ± 9.6% | 0.0532 ± 0.0006 |
| `decoupled_erase_write` | 4,658 | 31 | 200 | 1.12 KB | 100.0% | 59.0% ± 33.9% | 0.0566 ± 0.0180 |

### M5 Memory Editing — Timestamped Control (+t/T)

| Operator | Active Params | Hidden | Steps | State | Track 1 `edited_acc` | Track 2 `edited_acc` | Track 2 MSE |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `softmax_attention` | 4,752 | 32 | 200 | 1.03 KB | 92.7% | 96.5% ± 1.0% | 0.0151 ± 0.0038 |
| `tied_kv_attention` | 4,744 | 44 | 200 | 528 B | 10.8% | 42.7% ± 3.7% | 0.0591 ± 0.0013 |
| `linear_attention` | 4,752 | 32 | 200 | 576 B | 72.9% | 35.4% ± 6.6% | 0.0651 ± 0.0048 |
| `delta_rule` | 4,752 | 32 | 200 | 576 B | 94.8% | 69.8% ± 13.2% | 0.0557 ± 0.0075 |
| `gated_delta_rule` | 4,752 | 32 | 200 | 576 B | 95.5% | 73.3% ± 13.2% | 0.0544 ± 0.0071 |
| `decoupled_erase_write` | 4,751 | 31 | 200 | 1.12 KB | 100.0% | 95.1% ± 3.4% | 0.0319 ± 0.0050 |

## 4. Phase 04 — Audited Structural + Episodic Hypothesis & 6-Way Ablation

### 4.1 M4 Latent World with Exceptions (`exception_frac = 0.25`, $N_{\text{train}}=32, d=8$)

| Operator | State | Seen Struct MSE | Seen Exc MSE | Unseen ID MSE | Unseen OOD MSE | $\eta_{\text{MI}}$ |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| `structural_episodic` | 1.10 KB | 0.0060 ± 0.0015 | 0.0082 ± 0.0030 | 0.0071 ± 0.0013 | 0.0212 ± 0.0027 | 0.0302 |
| `structural_episodic_delta` | 800 B | 0.0421 ± 0.0034 | 0.0174 ± 0.0049 | 0.0585 ± 0.0038 | 0.1822 ± 0.0071 | 0.0198 |
| `softmax_attention` | 2.00 KB | 0.0133 ± 0.0023 | 0.0819 ± 0.0122 | 0.0782 ± 0.0111 | 0.2760 ± 0.0101 | 0.0056 |
| `softmax_bounded` | 1.00 KB | 0.0595 ± 0.0041 | 0.2026 ± 0.0220 | 0.1049 ± 0.0077 | 0.2973 ± 0.0223 | 0.0065 |
| `linear_attention` | 256 B | 2.9947 ± 0.4342 | 2.7885 ± 0.4269 | 1.8938 ± 0.2234 | 6.5017 ± 0.6565 | 0.0494 |
| `delta_rule` | 256 B | 0.1031 ± 0.0100 | 0.2732 ± 0.0225 | 0.1176 ± 0.0195 | 0.3881 ± 0.0425 | 0.0317 |
| `gated_delta_rule` | 256 B | 0.0806 ± 0.0101 | 0.2776 ± 0.0144 | 0.0904 ± 0.0138 | 0.2953 ± 0.0462 | 0.0288 |

### 4.2 6-Way Phase 04 Ablation Matrix (`linear_with_exceptions`, `exception_frac = 0.25`)

| Variant | State | Seen Struct MSE | Seen Exc MSE | Unseen ID MSE | Unseen OOD MSE |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `linear_bias` | 288 B | 18.6179 ± 3.2617 | 18.0800 ± 3.3146 | 15.7794 ± 2.6900 | 20.7353 ± 3.4037 |
| `delta_bias` | 288 B | 0.0881 ± 0.0181 | 0.2496 ± 0.0152 | 0.0951 ± 0.0178 | 0.2058 ± 0.0111 |
| `rls_only` | 612 B | 0.0030 ± 0.0004 | 0.2405 ± 0.0033 | 0.0053 ± 0.0009 | 0.0169 ± 0.0017 |
| `rls_slots_no_huber` | 1.10 KB | 0.0168 ± 0.0020 | 0.0673 ± 0.0096 | 0.0354 ± 0.0065 | 0.1119 ± 0.0105 |
| `rls_huber_no_drift` | 1.10 KB | 0.0073 ± 0.0021 | 0.0510 ± 0.0058 | 0.0066 ± 0.0014 | 0.0203 ± 0.0022 |
| `structural_episodic` | 1.10 KB | 0.0060 ± 0.0015 | 0.0082 ± 0.0030 | 0.0071 ± 0.0013 | 0.0212 ± 0.0027 |

### 4.3 World Complexity Comparison (Affine vs. Nonlinear Worlds)

| Operator | `linear` OOD MSE | `low_rank` OOD MSE | `polynomial` OOD MSE | `periodic` OOD MSE | State |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `structural_episodic` | 0.0008 ± 0.0003 | 0.0012 ± 0.0006 | 0.9632 ± 0.1200 | 0.2799 ± 0.0258 | 1.10 KB |
| `structural_episodic_delta` | 0.1467 ± 0.0301 | 0.1640 ± 0.0400 | 0.9848 ± 0.1174 | 0.1630 ± 0.0095 | 800 B |
| `softmax_attention` | 0.2353 ± 0.0413 | 0.2610 ± 0.0584 | 0.8992 ± 0.1169 | 0.2111 ± 0.0130 | 2.00 KB |
| `softmax_bounded` | 0.2688 ± 0.0411 | 0.2882 ± 0.0582 | 0.9776 ± 0.1134 | 0.2204 ± 0.0124 | 1.00 KB |
| `linear_attention` | 5.5524 ± 0.6286 | 5.7039 ± 1.5422 | 5.3219 ± 0.6413 | 2.1505 ± 0.0946 | 256 B |
| `delta_rule` | 0.0459 ± 0.0102 | 0.0434 ± 0.0083 | 1.1045 ± 0.1218 | 0.6564 ± 0.1033 | 256 B |
| `gated_delta_rule` | 0.0770 ± 0.0156 | 0.0748 ± 0.0094 | 1.0462 ± 0.1300 | 0.4645 ± 0.0571 | 256 B |

### 4.4 Empirical Memory Efficiency Pareto Frontiers

- **M1 Capacity ($N=32$, Min State Bytes vs. Max Recoverable Bits):** `linear_attention, softmax_bounded, structural_episodic_delta, structural_episodic, softmax_attention`
- **M4 Latent World + Exceptions (Min State Bytes vs. Min Unseen OOD MSE):** `gated_delta_rule, delta_bias, structural_episodic_delta, structural_episodic`

## 5. Phase 05 — Frontier Synthesis (Nonlinear TTT, Rule Shift, Amortized FLOPs & IB)

### 5.1 Nonlinear Worlds + Exceptions (`TTT-MLP + Episodic` & `Sparse Memory-MoE`)

| Operator | `polynomial` ID / OOD | `periodic` ID / OOD | `lin+exc` Exc / OOD | State |
| :--- | :---: | :---: | :---: | ---: |
| `ttt_nonlinear_episodic` | 0.0736 / 0.9281 | 0.1450 / 0.2270 | 0.0115 / 0.0651 | 3.41 KB |
| `sparse_memory_moe` | 0.0757 / 0.9940 | 0.1693 / 0.3285 | 0.0101 / 0.0265 | 1.86 KB |
| `structural_episodic` | 0.0722 / 1.0051 | 0.1603 / 0.2981 | 0.0094 / 0.0219 | 1.10 KB |
| `online_ridge_regression` | 0.0826 / 1.0168 | 0.1646 / 0.3094 | 0.1656 / 0.0799 | 612 B |
| `softmax_attention` | 0.1062 / 0.9375 | 0.1464 / 0.1987 | 0.0874 / 0.2775 | 2.00 KB |
| `delta_bias` | 0.1109 / 1.0092 | 0.2419 / 0.4099 | 0.2474 / 0.1908 | 288 B |

### 5.2 M8 Non-Stationary Rule-Shift Plasticity (Linear & Polynomial Shifts)

| Operator | Linear `new_id` / `new_ood` | Linear Adapt Ratio | Polynomial `new_id` / `new_ood` | State |
| :--- | :---: | ---: | :---: | ---: |
| `online_ridge_forgetting` | 0.0046 / 0.0139 | 49.14× | 0.1009 / 0.9911 | 612 B |
| `ttt_nonlinear_episodic` | 0.0442 / 0.1457 | 2.81× | 0.0933 / 0.9489 | 3.41 KB |
| `gated_delta_rule` | 0.0670 / 0.1745 | 2.89× | 0.1166 / 0.9857 | 288 B |
| `delta_bias` | 0.0336 / 0.0918 | 6.23× | 0.1249 / 1.0270 | 288 B |
| `softmax_attention` | 0.1164 / 0.3414 | 1.09× | 0.1438 / 0.9953 | 3.00 KB |
| `softmax_bounded` | 0.0631 / 0.2300 | 2.60× | 0.1184 / 0.9001 | 1.50 KB |
| `sparse_memory_moe` | 0.0331 / 0.1246 | 6.62× | 0.1004 / 0.9928 | 1.86 KB |

### 5.3 Amortized Compute Scaling ($O(T)$ Explicit vs. $O(1)$ Compiled Memory)

| Operator | $T=16$ FLOPs/q | $T=32$ FLOPs/q | $T=64$ FLOPs/q | $T=128$ FLOPs/q | $T=256$ FLOPs/q | OOD MSE @ $T=256$ | State @ $T=256$ |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `softmax_attention` | 576 | 1,152 | 2,304 | 4,608 | 9,216 | 0.1611 | 16.00 KB |
| `online_ridge_regression` | 144 | 144 | 144 | 144 | 144 | 0.0000 | 612 B |
| `delta_bias` | 144 | 144 | 144 | 144 | 144 | 0.0000 | 288 B |
| `structural_episodic` | 432 | 432 | 432 | 432 | 432 | 0.0000 | 612 B |
| `ttt_nonlinear_episodic` | 1,280 | 1,280 | 1,280 | 1,280 | 1,280 | 0.0000 | 2.91 KB |

### 5.4 Seen and Unseen Prediction Bit Proxies

The seen and unseen bit scores compare predictions with targets on each subset. Continuous scores sum per-coordinate Gaussian correlation proxies, which can double-count dependent outputs.

| World | Operator | State | Seen bit proxy | Unseen bit proxy | Unseen / seen | Unseen OOD MSE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `linear_with_exceptions` | `softmax_attention` | 2.00 KB | 362.0 | **62.4** | 0.173 | 0.2753 |
| `linear_with_exceptions` | `softmax_bounded` | 1.00 KB | 142.6 | **42.4** | 0.297 | 0.3227 |
| `linear_with_exceptions` | `linear_bias` | 288 B | 80.8 | **59.9** | 0.736 | 20.3120 |
| `linear_with_exceptions` | `delta_bias` | 288 B | 142.7 | **148.3** | 1.047 | 0.1740 |
| `linear_with_exceptions` | `gated_delta_rule` | 288 B | 104.2 | **103.3** | 1.003 | 0.1989 |
| `linear_with_exceptions` | `online_ridge_regression` | 612 B | 256.3 | **258.0** | 1.008 | 0.0829 |
| `linear_with_exceptions` | `structural_episodic` | 1.10 KB | 512.0 | **384.0** | 0.750 | 0.0193 |
| `linear_with_exceptions` | `ttt_nonlinear_episodic` | 3.41 KB | 510.6 | **258.9** | 0.507 | 0.0663 |
| `linear_with_exceptions` | `sparse_memory_moe` | 1.86 KB | 512.0 | **375.3** | 0.733 | 0.0243 |
| `polynomial` | `softmax_attention` | 2.00 KB | 381.4 | **26.0** | 0.068 | 0.9541 |
| `polynomial` | `softmax_bounded` | 1.00 KB | 124.7 | **15.8** | 0.127 | 1.0306 |
| `polynomial` | `linear_bias` | 288 B | 70.0 | **8.0** | 0.117 | 17.4346 |
| `polynomial` | `delta_bias` | 288 B | 116.5 | **17.0** | 0.148 | 1.0858 |
| `polynomial` | `gated_delta_rule` | 288 B | 84.8 | **13.8** | 0.165 | 1.0666 |
| `polynomial` | `online_ridge_regression` | 612 B | 225.3 | **25.9** | 0.116 | 1.0072 |
| `polynomial` | `structural_episodic` | 1.10 KB | 400.3 | **27.6** | 0.069 | 0.9913 |
| `polynomial` | `ttt_nonlinear_episodic` | 3.41 KB | 368.9 | **31.5** | 0.086 | 0.9488 |
| `polynomial` | `sparse_memory_moe` | 1.86 KB | 364.1 | **28.2** | 0.077 | 0.9881 |
