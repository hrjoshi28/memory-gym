# MemoryGym · Relearning-Cost Allocation, Causal Controls, and Compression Audits

The [regime-reactivation study](REGIME_REACTIVATION.md) established that bounded-byte dormant banks outperform sliding windows and single-state baselines under hidden transitions, while leaving two core questions open: (1) under **fixed byte budgets**, which coordinates of a dormant rule should a memory store—high-magnitude coordinates, shared subspace projections, FP16 quantized vectors, or the coordinates that are **slowest to relearn** when the regime returns? And (2) how do our causal controls, learned routers, and compression trade-offs hold up under **exact lineage tracking**, **unrelated-slot negative controls**, **4-phase $A \to B \to D \to A$ returns**, **OOD dwell/SNR shifts**, and **physical FP16/packed-flag baselines**?

![Relearning-Cost Reversal, Forked-State Controls, and Router Complexity Audit](figures/relearning_cost_reversal.svg)

## Experimental design & verification

All five sub-studies evaluate strictly **prequential** predictions on $d=8$ unit-norm linear-Gaussian streams ($\sigma = 0.35$, **512 paired histories/condition** = `16` seed batches × `32` histories, 95% percentile bootstrap CIs over seed batches). Persistent byte budgets are verified directly against live tensor storage (`untyped_storage().nbytes() // B`), replacing 4-byte validity floats with 1-byte `uint8` flags (`PackedIndependentBank` at $K=5$ is **413 B** exact; `FP16IndependentBank` stores physical `torch.float16` slot weights at **29 B/slot**, reaching **333 B** at $K=5$ and **420 B** at $K=8$).

Apple Silicon MPS ran with `PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1` in `121.4 s`; full CPU reference verification (`--verify-cpu`, `37.6 s`, including frozen-router CPU re-evaluation) matched across **4,087 compared numbers** (`max_abs_diff = 1.21e-6` on Part A1, `6.57e-6` on Part A2, `1.06e-3` on Part A3 online `eigh` subspace PCA, and `9.29e-7` on Part B).

---

## 1. Headline Result · Falsifiable Relearning-Cost Reversal (Part B1)

We construct $M = 6$ unit-norm regimes in $\mathbb{R}^8$ decomposed into a 4D shared block (`dims 0..3`, energy $1 - \alpha = 0.50$) and two **strictly equal-energy** private residual groups: Group 1 (`dims 4, 5`, energy $0.25$) and Group 2 (`dims 6, 7`, energy $0.25$). All $M$ initial regimes (`28` steps each) are observed under isotropic inputs $x_t \sim \mathcal{N}(0, I_8)$, and a randomized prior regime $m \in \{0, \dots, 4\}$ returns for `24` steps. Holding the **exact same rules $\theta_0 \dots \theta_5$, initial stream records, and isotropic evaluation queries** fixed, we swap **only** the return-phase input covariance:

- **`obs_g1`**: $\lambda_{\text{shared}} = 1.0$, $\lambda_{G1} = 2.0$ (fast to relearn), $\lambda_{G2} = 0.05$ (slow to relearn).
- **`obs_g2`**: $\lambda_{\text{shared}} = 1.0$, $\lambda_{G1} = 0.05$ (slow to relearn), $\lambda_{G2} = 2.0$ (fast to relearn).

At every return step $k = 0 \dots 7$ (pre-reveal), we measure exact isotropic population query MSE $\mathbb{E}_{x \sim \mathcal{N}(0, I_8)}[(x^\top(\hat{w}_k - \theta_{\text{ret}}))^2] = \|\hat{w}_k - \theta_{\text{ret}}\|_2^2$ alongside prequential on-stream excess MSE and the exact finite-$k$ Wishart Gaussian posterior prediction (`analytical_relearning_mse`). Analytical marginal relearning values $\Delta V_j(8)$ predict a **3.78×** higher storage value for slow coordinates (`0.8095–0.8098`) than for equal-energy fast coordinates (`0.2138–0.2141`).

### Exact reversal & analytical posterior verification ($K=5$, FP32, supplied regime ID)

| World | Policy | Bytes | Early Pop. MSE | Analytical MSE | Rel. Err | Early Preq. MSE | Paired Gain vs. Cold [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `obs_g1` | Rank-Only ($m=0$) | 333 | 0.3497 | 0.3517 | 0.58% | 0.2438 | +0.3261 [+0.3167, +0.3357] |
| `obs_g1` | Store-G1 ($m=2$) | 383 | 0.2524 | 0.2548 | 0.91% | 0.0510 | +0.4233 [+0.4114, +0.4357] |
| `obs_g1` | **Store-G2 ($m=2$)** | **383** | **0.1300** | **0.1313** | **1.04%** | 0.2284 | **+0.5458 [+0.5353, +0.5560]** |
| `obs_g1` | Energy-Only ($m=2$) | 383 | 0.1127 | — | — | 0.0908 | +0.5631 [+0.5501, +0.5762] |
| `obs_g1` | RC-Prior ($m=2$) | 383 | 0.1300 | 0.1313 | 1.04% | 0.2284 | +0.5458 [+0.5353, +0.5560] |
| `obs_g1` | **RC-Known ($m=2$)** | **383** | **0.1059** | — | — | 0.1428 | **+0.5699 [+0.5575, +0.5820]** |
| `obs_g1` | **RC-Online ($m=2$)** | **399** | **0.1060** | — | — | 0.1420 | **+0.5697 [+0.5574, +0.5819]** |
| `obs_g1` | Packed FP32 ($K=5$) | 413 | 0.0413 | 0.0430 | 4.12% | 0.0401 | +0.6345 [+0.6226, +0.6472] |
| `obs_g2` | Rank-Only ($m=0$) | 333 | 0.3500 | 0.3511 | 0.33% | 0.2302 | +0.3309 [+0.3224, +0.3392] |
| `obs_g2` | **Store-G1 ($m=2$)** | **383** | **0.1292** | **0.1306** | **1.08%** | 0.2139 | **+0.5517 [+0.5406, +0.5630]** |
| `obs_g2` | Store-G2 ($m=2$) | 383 | 0.2566 | 0.2549 | 0.67% | 0.0501 | +0.4242 [+0.4150, +0.4334] |
| `obs_g2` | Energy-Only ($m=2$) | 383 | 0.1126 | — | — | 0.0850 | +0.5683 [+0.5584, +0.5783] |
| `obs_g2` | RC-Prior ($m=2$) | 383 | 0.1292 | 0.1306 | 1.08% | 0.2139 | +0.5517 [+0.5406, +0.5630] |
| `obs_g2` | **RC-Known ($m=2$)** | **383** | **0.1041** | — | — | 0.1338 | **+0.5767 [+0.5660, +0.5879]** |
| `obs_g2` | **RC-Online ($m=2$)** | **399** | **0.1040** | — | — | 0.1313 | **+0.5769 [+0.5657, +0.5882]** |
| `obs_g2` | Packed FP32 ($K=5$) | 413 | 0.0414 | 0.0430 | 3.78% | 0.0392 | +0.6395 [+0.6280, +0.6513] |

Three sharp findings stand out immediately:
1. **Exact falsifiable preference reversal at identical rules, queries, and bytes (383 B):** On `obs_g1`, `Store-G2` (`0.1300`) beats `Store-G1` (`0.2524`) by **+0.1225** (`95% CI [+0.1144, +0.1308]`). Swapping only return observability to `obs_g2` **strictly reverses** the preference: `Store-G1` (`0.1292`) beats `Store-G2` (`0.2566`) by **−0.1274** (`95% CI [-0.1335, -0.1208]`). Empirical MSE tracks the analytical Wishart posterior within **0.33%–1.08%** across all fixed-mask regimes (note: at $m=1$, `RC-Prior` achieves `0.1756`/`0.1768` vs. fixed-index analytical `0.2413`/`0.2406` because tie-breaking selects the higher-magnitude of the two slow coordinates).
2. **Rule-conditioned `RC-Known` and `RC-Online` beat both fixed groups and `Energy-Only` on both worlds:** Combining observed residual energy $|\epsilon_j|^2$ with return observability $\lambda_j$ yields **`0.1059`** (`obs_g1`) and **`0.1041`** (`obs_g2`), beating `Energy-Only` (`0.1127` / `0.1126`) with strictly positive 95% CIs on both worlds (`+0.0068 [+0.0022, +0.0117]` and `+0.0084 [+0.0045, +0.0121]`). `RC-Online` (`399 B`, honestly charging `16 B` for `est_lambdas`) causally estimates $\hat{\lambda} = [2.14, 2.09, 0.077, 0.078]$ on `obs_g1` and $[0.081, 0.080, 1.96, 2.04]$ on `obs_g2`, matching `RC-Known` (`0.1060` / `0.1040`).
3. **Notice the prequential vs. population MSE split:** `Store-G1` on `obs_g1` has tiny *on-stream* prequential error (`0.0510`) because return inputs probe Group 1, yet terrible *population* error (`0.2524`) because Group 2 stays unlearned—a preview of the causal-routing tension in Section 2.

### Honest tight-cap crossover vs. `FP16IndependentBank`

| Policy | Bytes | `obs_g1` Pop. MSE | `obs_g1` Gain | `obs_g2` Pop. MSE | `obs_g2` Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 Indep ($K=3$) | 275 | 0.2968 | +0.3790 | 0.3003 | +0.3806 |
| Packed FP32 ($K=2$) | 278 | 0.4417 | +0.2341 | 0.4455 | +0.2354 |
| FP16 Indep ($K=4$) | 304 | 0.1713 | +0.5045 | 0.1725 | +0.5084 |
| RC-Known FP16 ($K=5, m=1$) | 308 | 0.1756 | +0.5002 | 0.1768 | +0.5040 |
| **RC-Known FP16 ($K=5, m=2$)** | **323** | **0.1059** | **+0.5699** | **0.1041** | **+0.5767** |
| Energy FP16 ($K=5, m=2$) | 323 | 0.1127 | +0.5631 | 0.1126 | +0.5683 |
| **FP16 Indep ($K=5$)** | **333** | **0.0413** | **+0.6345** | **0.0414** | **+0.6395** |
| RC-Online FP16 ($K=5, m=2$) | 339 | 0.1060 | +0.5697 | 0.1040 | +0.5769 |
| Packed FP32 ($K=4$) | 368 | 0.1713 | +0.5045 | 0.1725 | +0.5084 |
| RC-Known FP32 ($K=5, m=2$) | 383 | 0.1059 | +0.5699 | 0.1041 | +0.5767 |
| Packed FP32 ($K=5$) | 413 | 0.0413 | +0.6345 | 0.0414 | +0.6395 |

**Brutally honest boundary:** Relearning-cost selective storage wins cleanly **strictly inside the slot-eviction band** (`323 B < 333 B`): at a `325 B` cap, `FP16 Indep` is forced down to $K=4$ (`304 B`, evicting 1 of 5 regimes -> `0.1713` / `0.1725`), whereas `RC-Known FP16 (K=5, m=2)` (`323 B`) retains all 5 regimes and cuts MSE by **38%–40%** (`0.1059` / `0.1041`, also beating `Energy FP16` at the exact same `323 B`). Once the budget reaches **`333 B`** (just `+10 B` more at $M=6$), `FP16 Indep (K=5)` stores all 8 coordinates of all 5 regimes in FP16 with negligible quantization error (`0.0413` / `0.0414`), dominating every lossy $m < 4$ allocator (and saving `80 B` over `Packed FP32 K=5` at `413 B`).

---

## 2. Causal Routing Survival · The Identifiability–Relearning Double Reversal (Part B2)

What happens when regime identity is **hidden** (`supplied_regime_ids=False`), requiring the bank to detect transitions and identify which dormant slot matches the returning regime from incoming anisotropic observations $x_t$—both directly (`obs_g1` / `obs_g2`) and after an intervening near-novel distractor $D$ ($\|\theta_D - \theta_{\text{ret}}\|_2 = 0.35$, `causal_obs_g1` / `causal_obs_g2`)?

| Regime | Policy | Bytes | `g1` Pop. MSE | `g1` React8 | `g2` Pop. MSE | `g2` React8 | $D$ Late MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct_return` | Rank-Only ($K=6, m=0$) | 362 | 1.1511 | 39.3% | 1.1474 | 39.1% | — |
| `direct_return` | **Store-G1 ($K=6, m=2$)** | **422** | **1.0712** | **69.7%** | 1.1089 | 37.7% | — |
| `direct_return` | **Store-G2 ($K=6, m=2$)** | **422** | 1.1261 | 37.9% | **1.0527** | **70.1%** | — |
| `direct_return` | Energy-Only ($K=6, m=2$) | 422 | 1.0788 | 61.9% | 1.0886 | 61.1% | — |
| `direct_return` | RC-Prior ($K=6, m=2$) | 422 | 1.1261 | 37.9% | 1.1089 | 37.7% | — |
| `direct_return` | RC-Known ($K=6, m=2$) | 422 | 1.0908 | 56.8% | 1.0955 | 56.2% | — |
| `direct_return` | RC-Online ($K=6, m=2$) | 438 | 1.0770 | 61.7% | 1.0830 | 61.7% | — |
| `direct_return` | Packed FP32 ($K=5$) | 413 | 1.0449 | 59.8% | 1.0522 | 60.0% | — |
| `direct_return` | **FP16 Indep ($K=6$)** | **362** | **1.0052** | **64.8%** | **1.0197** | **65.0%** | — |
| `near_novel_d_return` | Rank-Only ($K=6, m=0$) | 362 | 0.1702 | 1.4% | 0.1656 | 0.8% | 0.2653 |
| `near_novel_d_return` | Store-G1 ($K=6, m=2$) | 422 | 0.1776 | 4.3% | 0.1654 | 1.0% | 0.2944 |
| `near_novel_d_return` | Store-G2 ($K=6, m=2$) | 422 | 0.1618 | 1.4% | 0.1697 | 2.3% | 0.2636 |
| `near_novel_d_return` | Energy-Only ($K=6, m=2$) | 422 | 0.1661 | 3.1% | 0.1653 | 2.9% | 0.2879 |
| `near_novel_d_return` | RC-Prior ($K=6, m=2$) | 422 | 0.1618 | 1.4% | 0.1654 | 1.0% | 0.2636 |
| `near_novel_d_return` | RC-Known ($K=6, m=2$) | 422 | 0.1959 | 2.7% | 0.1688 | 2.5% | 0.3001 |
| `near_novel_d_return` | RC-Online ($K=6, m=2$) | 438 | 0.1716 | 3.5% | 0.1693 | 2.9% | 0.2874 |
| `near_novel_d_return` | Packed FP32 ($K=5$) | 413 | 0.1893 | 5.9% | 0.1859 | 3.9% | 0.3198 |
| `near_novel_d_return` | **FP16 Indep ($K=6$)** | **362** | **0.1589** | **3.9%** | **0.1582** | **4.1%** | 0.2880 |

**Negative / surprise result — a clean Causal Double Reversal:** Under hidden transitions (`direct_return`), the preference **inverts back**:
- On `obs_g1`, `Store-G1` (`1.0712`, `69.7%` reactivation) beats `Store-G2` (`1.1261`, `37.9%` reactivation) by **−0.0548** (`95% CI [-0.0915, -0.0181]`).
- On `obs_g2`, `Store-G2` (`1.0527`, `70.1%` reactivation) beats `Store-G1` (`1.1089`, `37.7%` reactivation) by **+0.0562** (`95% CI [+0.0107, +0.1007]`).

**Mechanism (Identifiability–Relearning Duality):** Under causal routing, a dormant slot must first be *addressed* from incoming observations $x_t$ before it can warm-start relearning. Dropping the high-$\lambda$ coordinates (`Store-G2` in `obs_g1`) leaves large unexplained prediction variance on incoming return probes (`preq = 0.2284` vs. `0.0510` in Section 1), collapsing 8-step LLR reactivation from **69.7% -> 37.9%**. Thus, **retrieval-key optimality favors high-$\lambda$ coordinates** (maximizing causal slot identifiability), whereas **post-retrieval relearning optimality favors low-$\lambda$ coordinates** (minimizing Bayesian estimation error once identified). Under `near_novel_d_return`, the active fit after $D$ is already within $\delta = 0.35$ of $\theta_{\text{ret}}$ (`react8 = 0.8%–5.9%`, `pop = 0.158–0.196`), washing out both effects (`+0.0158 [-0.0015, +0.0343]` on `g1`, `-0.0044 [-0.0185, +0.0116]` on `g2`). In both causal settings, **`FP16 Indep (K=6, 362 B)` wins outright** because storing all 8 coordinates at 16-bit precision preserves both addressing keys and slow-to-relearn values simultaneously.

---

## 3. Forked-State 3-Step Oracle, Lineage Tracking & Negative Control (Part A1)

Using `run_forked_phase_controls`, we snapshot the exact causal state at the return boundary ($t_2$ on 3-phase `ABA`, $t_3$ on 4-phase `ABCA` and `ABDA`) and branch 5 identical-state forks, tracking exact evaluator-only `slot_lineage` (never exposed to causal policies):

| Stream | Policy (Bytes) | Ordinary | $t_{\text{sw}}$-Hint | $t_{\text{sw}}$+Slot | Switch Gap | Recog. Gap | Erase-True ($\Delta$) | Erase-Unrel ($\Delta$) | Lineage Ret. | Unrel. Erased |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `3phase_aba_t2` | Packed FP32 $K=2$ (278 B) | 0.8635 | 0.4862 | 0.0913 | +0.3773 | +0.3949 | 1.3065 (+0.4430) | 0.8504 (-0.0131) | 100.0% | 1.4% |
| `4phase_abca_t3` | Packed FP32 $K=2$ (278 B) | 1.0342 | 0.8662 | 0.1333 | +0.1680 | +0.7329 | 1.3164 (+0.2822) | 0.9164 (-0.1178) | 96.5% | 99.6% |
| `4phase_abda_t3` | Packed FP32 $K=2$ (278 B) | 0.1353 | 0.5536 | 0.0974 | -0.4183 | +0.4562 | 0.1368 (+0.0014) | 0.1307 (-0.0046) | 98.6% | 99.0% |
| `3phase_aba_t2` | Packed FP32 $K=5$ (413 B) | 0.8621 | 0.4836 | 0.0913 | +0.3785 | +0.3923 | 1.3065 (+0.4444) | 0.8504 (-0.0117) | 100.0% | 1.4% |
| `4phase_abca_t3` | **Packed FP32 $K=5$ (413 B)** | **0.9099** | **0.4887** | **0.0882** | **+0.4212** | **+0.4004** | **1.2780 (+0.3681)** | **0.8988 (-0.0111)** | **100.0%** | **99.6%** |
| `4phase_abda_t3` | Packed FP32 $K=5$ (413 B) | 0.1344 | 0.5705 | 0.0903 | -0.4361 | +0.4802 | 0.1363 (+0.0019) | 0.1293 (-0.0051) | 99.8% | 99.0% |

- **Switching lag vs. slot recognition:** On `3phase_aba_t2` and `4phase_abca_t3` ($K=5$), switching detection lag (`+0.3785` / `+0.4212`) and post-switch slot recognition (`+0.3923` / `+0.4004`) split the total oracle gap almost exactly **50% / 50%**.
- **Specificity proven by `erase_unrelated_slot`:** On `4phase_abca_t3` (where slot $B$ is dormant at $t_3$, `99.6%` unrelated erasure coverage), erasing **slot $A$** collapses return MSE (`0.9099 -> 1.2780`, `+0.3681`), whereas erasing **unrelated slot $B$** leaves return MSE intact (`0.9099 -> 0.8988`, `-0.0111`; and `-0.1178` at $K=2$ because removing a distractor slot removes a competing LLR candidate).
- **Exact lineage vs. legacy `dist <= 0.45` audit:** At end of 3-phase `ABD`, exact lineage retention of $A$ is `98.6%` (`K=2` frozen) vs. `93.8%` under legacy `dist <= 0.45` (`-4.9%` undercount), widening to `88.9%` vs. `71.9%` (`-17.0%`) under `K=2` mutable writeback. On 4-phase `ABDA`, reusing $A$ during $D$ does not damage Phase-4 return (`0.1344` vs. `ABCA` `0.9099`) because the active fit after $D$ already starts within $\delta = 0.35$ of $\theta_A$ (which also explains why forcing a cold `t3_hint_only` reset hurts `ABDA` from `0.1344 -> 0.5705`).

---

## 4. Router Complexity Audit & OOD Generalization (Part A2)

We compare four routers on **identical pre-switch forked states** (`Packed FP32 K=2`, `278 B` dynamic state): `default_llr` (`0` tuned params), `val_tuned_llr` (`2` params, `8 B`, grid-tuned `(5.5, 2.5)` on disjoint validation seeds), `logistic_27p` (`27` params, `108 B`), and `mlp_195p` (`195` params, `780 B`), with both learned routers trained identically via 2-round DAgger + analytical log-odds calibration on disjoint training seeds:

| Router | Static Params (Bytes) | ID ABA | ID Gain | ID No-Sw | ABDA P4 | $D$-Damage (ABDA−ABCA) | Short Dwell `(10, 18)` | Long Dwell `(40, 56)` (No-Sw) | SNR=2.0 $D$-Late |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `default_llr` | 0 (0 B) | 0.8438 | +0.4664 | 0.0% | **0.1345** | -0.8806 | 1.3877 | 0.7544 (0.8%) | 0.2857 |
| `val_tuned_llr` | 2 (8 B) | 0.8197 | +0.5209 | 0.6% | 0.1350 | -0.8628 | 1.3664 | 0.7319 (2.0%) | 0.2829 |
| **`logistic_27p`** | **27 (108 B)** | **0.7734** | **+0.6624** | **0.2%** | 0.1483 | **-0.9043** | **1.3633** | 0.7485 (**0.6%**) | 0.2473 |
| `mlp_195p` | 195 (780 B) | **0.7387** | **+0.7105** | 2.5% | 0.1566 | -0.8828 | **1.4564** | **0.6202** (3.7%) | **0.2384** |

**Honest complexity verdict:** The 195-parameter MLP wins in-distribution (`0.7387` vs. `0.7734`) and on long dwell (`0.6202`), **but degrades on short-dwell OOD (`1.4564`, worse than every simpler router including 0-param Default LLR at `1.3877`) and raises stationary false-switch rates (`2.5%` ID, `3.7%` long dwell)**. By contrast, the **27-parameter Logistic Router (`108 B` static)** captures most of the ID gain (`+0.6624` vs. `+0.7105`), wins short-dwell OOD (`1.3633`), and keeps stationary false switches near zero (`0.2%` ID, `0.6%` short/long dwell). Across $\delta/\sigma \in \{0.5, 1.0, 2.0\}$, the exact Student-$t_8$ Bayes binary identification floor is **`24.98% / 9.75% / 1.11%`** (fixed-norm Gaussian approximation: `23.98% / 7.86% / 0.23%`), whereas all four causal routers incur `39.5%–49.6%` 8-step `ABA`/`ABD` confusion due to switch-detection lag and early `ABD` false reactivations (`68.2%–76.0%` at SNR=2.0) prior to `prior_shrinkage` refinement.

---

## 5. Multi-Cap Compression Sweep (Part A3)

We sweep four byte caps (`280, 360, 425, 520 B`) and four out-of-subspace residual energies ($\alpha_{\text{res}} \in \{0.0, 0.25, 0.5, 1.0\}$) with $M=6$ regimes, $d=8, r=4$, isotropic inputs, and randomized returning regime (showing `280, 360, 425 B` for $\alpha \in \{0.0, 0.5, 1.0\}$ plus the `425 B` causal hidden-transition check; full `520 B` and $\alpha=0.25$ cells are in the archived JSON):

| $\alpha_{\text{res}}$ / Mode | Cap (B) | Policy | Bytes | Eviction | Slot Recon MSE | Early Pop. MSE | Paired Gain |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.00 (supplied) | 280 | Packed FP32 ($K=2$) | 278 | 56.6% | 0.5751 | 0.2707 | +0.1947 |
| 0.00 (supplied) | 280 | **FP16 Indep ($K=3$)** | **275** | **37.3%** | **0.3856** | **0.1820** | **+0.2834** |
| 0.00 (supplied) | 280 | Subspace PCA $r=2$ ($K=1$, fp16) | 269 | 77.7% | 0.7814 | 0.3613 | +0.1041 |
| 0.00 (supplied) | 280 | Hybrid $r=1$ ($K=2, F=1$, fp16) | 267 | 56.6% | 0.6309 | 0.3176 | +0.1478 |
| 0.00 (supplied) | 360 | Packed FP32 ($K=3$) | 323 | 37.3% | 0.3856 | 0.1820 | +0.2834 |
| 0.00 (supplied) | 360 | **FP16 Indep ($K=5$)** | **333** | **0.0%** | **0.0197** | **0.0175** | **+0.4479** |
| 0.00 (supplied) | 360 | Subspace PCA $r=4$ ($K=2$, fp16) | 358 | 56.6% | 0.5751 | 0.2707 | +0.1947 |
| 0.00 (supplied) | 360 | Hybrid $r=4$ ($K=1, F=1$, fp16) | 354 | 77.7% | 0.7814 | 0.3613 | +0.1041 |
| 0.50 (supplied) | 280 | Packed FP32 ($K=2$) | 278 | 58.2% | 0.6037 | 0.3970 | +0.2518 |
| 0.50 (supplied) | 280 | **FP16 Indep ($K=3$)** | **275** | **37.7%** | **0.4083** | **0.2694** | **+0.3794** |
| 0.50 (supplied) | 280 | Subspace PCA $r=2$ ($K=1$, fp16) | 269 | 77.7% | 0.7885 | 0.5125 | +0.1363 |
| 0.50 (supplied) | 280 | Hybrid $r=1$ ($K=2, F=1$, fp16) | 267 | 58.2% | 0.6436 | 0.4309 | +0.2179 |
| 0.50 (supplied) | 360 | Packed FP32 ($K=3$) | 323 | 37.7% | 0.4083 | 0.2694 | +0.3794 |
| 0.50 (supplied) | 360 | **FP16 Indep ($K=5$)** | **333** | **0.0%** | **0.0492** | **0.0442** | **+0.6046** |
| 0.50 (supplied) | 360 | Subspace PCA $r=4$ ($K=2$, fp16) | 358 | 58.2% | 0.6037 | 0.3970 | +0.2518 |
| 0.50 (supplied) | 360 | Hybrid $r=4$ ($K=1, F=1$, fp16) | 354 | 77.7% | 0.7885 | 0.5125 | +0.1363 |
| 0.50 (supplied) | 425 | Packed FP32 ($K=5$) | 413 | 0.0% | 0.0492 | 0.0442 | +0.6046 |
| 0.50 (supplied) | 425 | **FP16 Indep ($K=8$)** | **420** | **0.0%** | **0.0492** | **0.0442** | **+0.6046** |
| 0.50 (supplied) | 425 | Subspace PCA $r=4$ ($K=5$, fp16) | 421 | 0.0% | 0.0601 | 0.0537 | +0.5951 |
| 0.50 (supplied) | 425 | Hybrid $r=4$ ($K=4, F=1$, fp16) | 417 | 16.6% | 0.2071 | 0.1449 | +0.5039 |
| 1.00 (supplied) | 360 | **FP16 Indep ($K=5$)** | **333** | **0.0%** | **0.0202** | **0.0181** | **+0.4428** |
| 1.00 (supplied) | 425 | Packed FP32 ($K=5$) | 413 | 0.0% | 0.0202 | 0.0181 | +0.4428 |
| 1.00 (supplied) | 425 | **FP16 Indep ($K=8$)** | **420** | **0.0%** | **0.0202** | **0.0181** | **+0.4428** |
| 0.50 (causal) | 425 | Packed FP32 ($K=5$) | 413 | 22.3% | 0.5219 | 1.0154 | +0.2748 |
| 0.50 (causal) | 425 | **FP16 Indep ($K=8$)** | **420** | **1.2%** | **0.2014** | **0.9773** | **+0.3386** |
| 0.50 (causal) | 425 | Subspace PCA $r=4$ ($K=5$, fp16) | 421 | 22.3% | 0.5536 | 1.0376 | +0.2508 |
| 0.50 (causal) | 425 | Hybrid $r=4$ ($K=4, F=1$, fp16) | 417 | 29.1% | 0.6095 | 1.0549 | +0.2528 |

**Brutally honest compression verdict:** **`FP16IndependentBank` dominates `PackedIndependentBank`, `RankOnlySubspaceBank`, and `HybridFullResidualBank` at every byte cap (`280–520 B`) and every $\alpha_{\text{res}} \in [0, 1]$**, including causal hidden-transition rollouts at `425 B` (`1.2%` eviction vs. `22.3%–29.1%`). Storing an `8 × 4` FP32 online PCA basis costs `128 B` upfront—worth `4.4` full FP16 slots—so online subspace compression cannot beat physical FP16 quantization at $M=6, d=8$. Packing validity flags to `uint8` alone already drops FP32 $K=5$ from `428 B -> 413 B`, and FP16 drops it further to **`333 B`** with zero measurable distortion (`0.0492` vs. `0.0492`).

---

## Scope, failure boundaries, and next experiment

- **Where relearning-cost allocation succeeds:** When regime identity is supplied (or decoupled from coordinate storage) inside the tight slot-eviction band (`323 B` vs. `333 B` at $M=6$), prioritizing slow-to-relearn coordinates produces an exact falsifiable preference reversal matching analytical Wishart predictions within `1.1%` and cuts MSE by `38%–40%` over evicting a full FP16 slot.
- **Where it fails honestly:** (1) Above the full-FP16 slot threshold (`>= 333 B` at $M=6$), storing full FP16 vectors dominates lossy coordinate selection; (2) under **coupled causal routing** (Part B2), dropping high-$\lambda$ coordinates harms slot identifiability (`react8` drops `70% -> 38%`), producing a clean double reversal; (3) `MLPBankRouter` (`195` params) overfits training dwell lengths and loses to `LogisticBankRouter` (`27` params) on short-dwell OOD.
- **Next experiment:** Explicitly **decouple compact retrieval keys from relearning-cost values**—storing tiny quantized addressing sketches (weighted by high $\lambda_j$ for fast causal LLR recognition) alongside slow-to-relearn value coordinates (weighted by $\Delta V_j(H)$) at high regime counts ($M \ge 20$) where even FP16 independent slots hit the eviction wall.

[Raw MPS results](../../memory_gym/results/relearning_study_mps.json)

## Reproduce

From the repository root with the MemoryGym Python environment active:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 \
  python -m memory_gym.experiments.relearning_study --device mps --verify-cpu \
  --output audit-output/relearning_study_mps.json \
  --figure audit-output/relearning_cost_reversal.svg
```

Use `--device cpu` for the CPU-only path. For a quick smoke run, set `--seed-count 2 --batch-size 4`.
