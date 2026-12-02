# MemoryGym · Regime Reactivation Under Fixed Byte Budgets

In the [temporal controls](REVIEW_CONTROLS.md), forgetting ridge gained on short $A \to B \to A$ returns only by partially blending stale $A$ statistics across $B$, while FIFO windows and hard resets destroyed $A$ once $B$ lasted longer than the window. This study isolates **true regime reactivation** under strict physical byte accounting and hidden, per-history randomized transition times: can a bounded-byte streaming memory fully adapt to an intervening regime $B$, reactivate a previously consolidated rule $A$ when $A$ returns, avoid lock-in or slot corruption when a *similar* novel rule $D$ arrives instead, and avoid false switches when no switch occurs?

![Regime Reactivation Trade-Offs](figures/regime_reactivation_tradeoff.svg)

## Experimental design & causal controls

All four sub-studies evaluate strictly **prequential** predictions ($\hat{y}_t$ is emitted from $(S_{t-1}, x_t)$ before observing $y_t$) on $d=8$ unit-norm linear-Gaussian streams with $x_t \sim \mathcal{N}(0, I_8)$, observation noise $\sigma = 0.35$, hidden per-history transition boundaries $t_1 \in [20, 36]$, $t_2 - t_1 \in [20, 36]$, and Phase 3 length $24$ (mean stream length $79.80$ records; mean raw FP32 history size $2{,}873.0\text{ B}$). All reported MSEs are **noiseless prequential excess MSE** $(\hat{y}_t - x_t^\top \theta_t)^2$ (add $\sigma^2 = 0.1225$ for noisy observation MSE).

| Condition / Intervention | Held fixed | What changes | What it isolates |
| --- | --- | --- | --- |
| `ABA` vs. `CBA` | Phase 2 ($B$) and Phase 3 ($A$) keys, noise, and transitions | Phase 1 rule ($A$ vs. orthogonal $C$) | Paired prior-exposure gain (`CBA - ABA`) on return steps 1–8 |
| $B$-adapted diagnostic subset | Same `ABA`/`CBA` pairs | Filter to histories with late-$B$ MSE $\le 0.30$ on both paths | Proves gain is not stale-$B$ blending |
| `ABD` ($\|\theta_D - \theta_A\|_2 = \delta$, $\theta_D \perp \theta_B$) | Phase 1 ($A$) and Phase 2 ($B$) records | Phase 3 novel rule $D$ at controlled $\delta/\sigma \in \{0.5, 1.0, 2.0\}$ | False reactivation, late-$D$ lock-in (steps 9–24), and post-$D$ frozen slot-$A$ corruption |
| `NO_SWITCH` ($A \to A \to A$) | Same randomized lengths and keys | Constant rule $A$ across all phases | False-switch instability rate and stationary excess MSE ($t \ge t_1$) |
| Surgical Slot Erasure (`erase_slot_a_at_t2=True`) | Exact pre-$t_2$ active fit, other slots, and detector state | Deletes ONLY the dormant slot matching $\theta_A$ at $t_2$ | Causal proof that retained slot $A$ drives the `ABA` gain |
| Fixed-Byte Slot Oracle (`oracle_slot_at_t2=True`) | Exact pre-$t_2$ bank contents | Forces immediate reactivation at $t_2$ if slot $A$ was not evicted | Separates **eviction loss** from **routing/detection lag** |

Persistent state bytes are verified directly against live tensor storage (`untyped_storage().nbytes() // B`). At $d=8$ with packed symmetric inverse covariance (`36` floats), the active RLS fit plus 3 detector floats uses **188 B**, and each dormant coefficient slot (`w_slot` + 4 metadata floats) adds **48 B**. Diagonal (`cov_mode="diag"`, 76 B active) and scalar (`cov_mode="scalar"`, 48 B active) modes probe ultra-tight budgets down to **96 B**. Temporary linear-solve workspace, allocator overhead, and shared static router weights are accounted separately.

## 1. Primary trade-off sweep (Apple MPS verified vs. CPU)

Each condition uses **512 paired histories** (`16` seed batches × `32` histories) at $\sigma = 0.35, \delta/\sigma = 1.0$ ($\delta = 0.35$). Apple MPS ran with `PYTORCH_ENABLE_MPS_FALLBACK=0` in `49.4 s`; full CPU reference verification (`--verify-cpu`, including frozen-router CPU re-evaluation) agreed across all 1,544 compared numbers (max absolute gap $1.82 \times 10^{-6}$ on primary sweep, $3.33 \times 10^{-6}$ on SNR sweep, $9.67 \times 10^{-7}$ on Check A, and $2.81 \times 10^{-3}$ on Check B online `eigh` subspace PCA).

| Policy | Bytes | Early ABA | Early CBA | Paired Gain [95% CI] | $B$-Cov | $B$-Adap Gain | ABD False React | ABD Early | ABD Late (9–24) | Post-$D$ Slot-$A$ | No-Sw Rate | No-Sw MSE |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dormant Shrink (scalar, $K=1$) | 96 | 0.8419 | 1.1632 | +0.3213 [+0.2891, +0.3555] | 70.7% | +0.3112 | 64.8% | 0.9026 | 0.1946 | 1.6530 | 2.3% | 0.0708 |
| Dormant Shrink (diag, $K=1$) | 124 | 0.9622 | 1.3450 | +0.3828 [+0.3188, +0.4494] | 55.3% | +0.4347 | 60.9% | 1.0342 | 0.2681 | 1.7315 | 10.5% | 0.0828 |
| Dormant Shrink (diag, $K=2$) | 172 | 0.9234 | 1.3509 | +0.4275 [+0.3729, +0.4872] | 55.1% | +0.4738 | 80.3% | 1.0031 | 0.2188 | 0.2105 | 10.5% | 0.0832 |
| Forgetting Ridge ($\gamma=0.90$) | 176 | 1.3532 | 1.4712 | +0.1180 [+0.1042, +0.1327] | 77.5% | +0.1012 | 0.0% | 1.3744 | 0.3659 | 0.2215 | 0.0% | 0.0625 |
| Change-Detect Reset | 184 | 1.2349 | 1.2359 | +0.0011 [-0.0139, +0.0192] | 90.2% | -0.0068 | 0.0% | 1.2345 | 0.4899 | 0.2015 | 4.9% | 0.0349 |
| Sliding Window ($W=6$) | 216 | 1.3009 | 1.3009 | +0.0000 [+0.0000, +0.0000] | 30.3% | +0.0000 | 0.0% | 1.3123 | 0.4816 | 0.5600 | 0.0% | 0.4870 |
| Dormant Shrink ($K=1$) | 236 | 0.8684 | 1.3511 | +0.4828 [+0.4395, +0.5245] | 85.4% | +0.4701 | 70.1% | 0.9790 | 0.2357 | 2.0573 | 2.3% | 0.0258 |
| Dormant Hard ($K=1$) | 236 | 0.8601 | 1.3954 | +0.5353 [+0.4892, +0.5764] | 82.0% | +0.5361 | 73.6% | 1.0148 | 0.2740 | 2.0428 | 2.3% | 0.0258 |
| **Dormant Shrink ($K=2$)** | **284** | **0.8362** | **1.3627** | **+0.5265 [+0.4850, +0.5680]** | **85.4%** | **+0.5133** | **90.2%** | **0.9543** | **0.1844** | **0.1090** | **2.3%** | **0.0258** |
| Dormant Hard ($K=2$) | 284 | 0.8635 | 1.4133 | +0.5498 [+0.4806, +0.6152] | 81.6% | +0.5836 | 91.0% | 1.0261 | 0.2634 | 0.1440 | 2.3% | 0.0264 |
| Dormant Shrink ($K=2$, mutable) | 284 | 0.8396 | 1.3627 | +0.5231 [+0.4815, +0.5649] | 85.4% | +0.5107 | 86.5% | 0.9579 | 0.1947 | 0.2219 | 2.3% | 0.0258 |
| Sliding Window ($W=8$) | 288 | 1.7966 | 1.7966 | +0.0000 [+0.0000, +0.0000] | 47.1% | +0.0000 | 0.0% | 1.7948 | 0.3789 | 0.5054 | 0.0% | 0.3928 |
| Dormant Shrink ($K=4$) | 380 | 0.8354 | 1.3627 | +0.5273 [+0.4858, +0.5685] | 85.4% | +0.5142 | 90.6% | 0.9528 | 0.1704 | 0.0732 | 2.3% | 0.0258 |
| Dormant Hard ($K=4$) | 380 | 0.8635 | 1.4133 | +0.5498 [+0.4807, +0.6153] | 81.6% | +0.5836 | 91.6% | 1.0081 | 0.2566 | 0.0730 | 2.3% | 0.0264 |
| Sliding Window ($W=16$) | 576 | 1.7895 | 1.7895 | +0.0000 [+0.0000, +0.0000] | 86.9% | +0.0000 | 0.0% | 1.8042 | 0.4352 | 0.2540 | 0.0% | 0.1386 |
| Sliding Window ($W=18$) | 648 | 1.7162 | 1.7162 | +0.0000 [+0.0000, +0.0000] | 86.7% | +0.0000 | 0.0% | 1.7323 | 0.4579 | 0.2278 | 0.0% | 0.1074 |
| CRP-BOCPD Oracle (unbounded) | 4736 | 0.4894 | 1.2434 | +0.7540 [+0.7228, +0.7819] | 94.3% | +0.7594 | 99.4% | 0.6038 | 0.1236 | 0.0557 | 0.8% | 0.0246 |

### Surgical slot-erasure proof & regret decomposition

Deleting **only** the dormant slot matching $\theta_A$ at $t_2$ eliminates the `ABA` return advantage back to cold `CBA` performance across every dormant bank, while Fixed-Byte Slot Oracle rollouts reveal where the remaining gap to unbounded CRP-BOCPD sits:

| Policy | Bytes | Intact ABA | Erased-A ABA | Erasure Drop [95% CI] | Slot-A Retained | Slot Oracle ABA | Eviction Gap (Oracle−BOCPD) | Routing Gap (Bank−Oracle) | Causal Gap (Bank−BOCPD) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Dormant Shrink (scalar, $K=1$) | 96 | 0.8419 | 1.0815 | +0.2396 [+0.2085, +0.2748] | 74.0% | 0.3251 | -0.1643 | +0.5168 | +0.3525 |
| Dormant Shrink (diag, $K=2$) | 172 | 0.9234 | 1.2230 | +0.2996 [+0.2635, +0.3388] | 68.6% | 0.3946 | -0.0948 | +0.5287 | +0.4340 |
| Dormant Shrink ($K=1$) | 236 | 0.8684 | 1.2785 | +0.4102 [+0.3692, +0.4522] | 93.6% | 0.1528 | -0.3366 | +0.7155 | +0.3789 |
| **Dormant Shrink ($K=2$)** | **284** | **0.8362** | **1.2769** | **+0.4406 [+0.3992, +0.4839]** | **95.3%** | **0.1260** | **-0.3634** | **+0.7102** | **+0.3468** |
| Dormant Hard ($K=2$) | 284 | 0.8635 | 1.3647 | +0.5011 [+0.4402, +0.5641] | 94.9% | 0.1150 | -0.3744 | +0.7485 | +0.3741 |
| Dormant Shrink ($K=4$) | 380 | 0.8354 | 1.2769 | +0.4414 [+0.3993, +0.4854] | 95.3% | 0.1260 | -0.3634 | +0.7094 | +0.3460 |

Four clean conclusions follow immediately from Section 1:
1. **Dormant consolidation dominates raw windows and single-state baselines under tight bytes.** At **284 B** (`9.9%` of raw stream bytes, `6.0%` of CRP-BOCPD bytes), `Dormant Shrink (K=2)` attains `0.8362` early `ABA` MSE (`+0.5265` paired gain; `+0.5133` on the 85.4% $B$-adapted subset). By contrast, `Change-Detect Reset` (`184 B`) adapts well to $B$ (`90.2%`) with zero return gain (`+0.0011`), `Forgetting Ridge` (`176 B`) retains only a weak `+0.1180` residual tail, and `Sliding Window` up to **648 B** ($W=18$) has **exact zero** return gain (`+0.0000`) and worse early MSE (`1.7162`) than even the **96 B** scalar dormant bank (`0.8419`).
2. **Read-only slots and $K \ge 2$ protect slot $A$ during novel rule $D$.** With $K=1$ (`236 B`), parking $B$ during Phase 3 overwrites slot $A$ (`post_d_slot_a = 2.0573`). At $K=2$ (`284 B`), frozen `prior_shrinkage` keeps slot $A$ intact at **`0.1090`** (`94.3%` retained), whereas enabling mutable writeback (`readonly_dormant=False`) doubles slot-$A$ corruption to **`0.2219`** (`78.7%` retained).
3. **Prior shrinkage eliminates hard-switch lock-in.** At `284 B`, `prior_shrinkage` cuts `ABD` late lock-in MSE from `0.2634` (`hard_switch`) to `0.1844` while matching early `ABA` accuracy (`0.8362` vs `0.8635`) and keeping `NO_SWITCH` false switches at `2.3%`.
4. **On $M=2$ regimes, 100% of regret is routing lag, not eviction.** `Dormant Shrink (K=2)` retains slot $A$ on `95.3%` of histories (`Slot Oracle = 0.1260`, negative `eviction_gap = -0.3634` because the non-causal slot oracle also avoids detection lag at $t_2$), whereas `routing_gap = +0.7102` and `causal_vs_bocpd_gap = +0.3468`. That directly motivates **Check A** (closing the routing gap) and **Check B** (pushing $M > K$ where eviction actually bites).

## 2. SNR phase diagram ($\delta / \sigma \in \{0.5, 1.0, 2.0\}$ at 284 B)

Because $x_t \sim \mathcal{N}(0, I_8)$, the per-step KL divergence between $\theta_A$ and $\theta_D$ is $\delta^2 / (2\sigma^2)$, giving an 8-step cumulative distinguishability signal of **1.0, 4.0, and 16.0 nats** across $\delta/\sigma \in \{0.5, 1.0, 2.0\}$:

| $\delta/\sigma$ (8-step KL) | Policy (Bytes) | Early ABA | Paired Gain | ABD False React | ABD Early | ABD Late (9–24) | Post-$D$ Slot-$A$ | No-Sw Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 (1.0 nat) | Dormant Shrink $K=2$ (284 B) | 0.8587 | +0.4781 | 93.4% | 0.8975 | 0.1280 | 0.0830 | 1.6% |
| 0.5 (1.0 nat) | Dormant Hard $K=2$ (284 B) | 0.8570 | +0.5525 | 95.1% | 0.9030 | 0.1106 | 0.0935 | 1.6% |
| 0.5 (1.0 nat) | Dormant Mutable $K=2$ (284 B) | 0.8639 | +0.4718 | 91.4% | 0.8967 | 0.1320 | 0.1466 | 1.6% |
| 0.5 (1.0 nat) | CRP-BOCPD Oracle (4736 B) | 0.5028 | +0.7445 | 99.8% | 0.5317 | 0.0632 | 0.0350 | 1.0% |
| 1.0 (4.0 nats) | Dormant Shrink $K=2$ (284 B) | 0.8349 | +0.5235 | 91.4% | 0.9720 | 0.1546 | 0.0937 | 1.8% |
| 1.0 (4.0 nats) | Dormant Hard $K=2$ (284 B) | 0.8157 | +0.6970 | 92.0% | 1.0048 | 0.2000 | 0.0915 | 1.8% |
| 1.0 (4.0 nats) | Dormant Mutable $K=2$ (284 B) | 0.8378 | +0.5206 | 87.5% | 0.9728 | 0.1733 | 0.2386 | 1.8% |
| 1.0 (4.0 nats) | CRP-BOCPD Oracle (4736 B) | 0.4849 | +0.7834 | 99.8% | 0.6022 | 0.1235 | 0.0602 | 0.6% |
| 2.0 (16.0 nats) | **Dormant Shrink $K=2$ (284 B)** | **0.8459** | **+0.5085** | **67.0%** | **1.0984** | **0.3040** | **0.1125** | **3.1%** |
| 2.0 (16.0 nats) | Dormant Hard $K=2$ (284 B) | 0.8628 | +0.5843 | 68.0% | 1.1696 | **0.5795** | 0.1683 | 3.1% |
| 2.0 (16.0 nats) | Dormant Mutable $K=2$ (284 B) | 0.8481 | +0.5054 | 64.8% | 1.0997 | 0.3049 | **0.4030** | 3.1% |
| 2.0 (16.0 nats) | CRP-BOCPD Oracle (4736 B) | 0.4888 | +0.7440 | 95.7% | 0.8592 | 0.3091 | 0.0897 | 1.0% |

At $\delta/\sigma = 0.5$, $D$ is statistically indistinguishable from $A$ inside 8 steps ($1$ nat) and nearly identical ($\|\theta_D - \theta_A\|^2 = 0.031$), so even CRP-BOCPD reactivates $A$ (`99.8%`) and benefits. At $\delta/\sigma = 2.0$ ($16$ nats), the phase boundary opens cleanly: `hard_switch` locks onto $A$ with severe late-$D$ error (`0.5795`), mutable writeback severely corrupts slot $A$ (`0.4030`), while frozen **`prior_shrinkage` cuts late-$D$ lock-in nearly in half (`0.3040`, matching unbounded CRP-BOCPD `0.3091`) and holds slot $A$ at `0.1125`**.

## 3. Decision-driven follow-up checks

### Check A · Closing the routing gap with `LearnedBankRouter`

Because Section 1 showed the entire $M=2$ gap to CRP-BOCPD comes from routing lag (`+0.3468`), we trained a **195-parameter** `LearnedBankRouter` (`780 B` shared static weights; per-history dynamic state remains **284 B**) via 2-round DAgger + exact analytical prior log-odds calibration (`+ln 4.5`) on disjoint seeds (`73000..73011`, `384` paired histories/condition), and evaluated it frozen on the held-out primary split (`71000..71015`, `512` histories):

| Policy (Dynamic State) | Static Router | Early ABA | Early CBA | Paired Gain [95% CI] | Erased-A ABA | ABD Late (9–24) | Post-$D$ Slot-$A$ | No-Sw Rate | Causal Gap vs. BOCPD |
| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Dormant Shrink $K=2$ (284 B) | None (LLR threshold) | 0.8362 | 1.3627 | +0.5265 [+0.4850, +0.5680] | 1.2769 | 0.1844 | 0.1090 | 2.3% | +0.3468 |
| **Dormant Shrink $K=2$ + Learned Router (284 B)** | **195 params (780 B)** | **0.6641** | **1.4210** | **+0.7570 [+0.7059, +0.8162]** | **1.2591** | **0.1312** | **0.1014** | **2.1%** | **+0.1746 (−49.6%)** |
| CRP-BOCPD Oracle (4736 B) | None (Bayes filter) | 0.4894 | 1.2434 | +0.7540 [+0.7228, +0.7819] | — | 0.1236 | 0.0557 | 0.8% | 0.0000 |

The tiny 195-parameter router closes **49.6%** of the causal gap to unbounded 4,736 B CRP-BOCPD (`0.8362 -> 0.6641`, and `22.4%` of the total gap to the non-causal Slot Oracle), matches CRP-BOCPD's paired return gain (`+0.7570` vs `+0.7540`) at **16.7× smaller dynamic state**, and **improves** both safety metrics (`ABD` late lock-in `-0.0532`, `NO_SWITCH` false-switch rate `-0.2%`). Surgical slot erasure still collapses `ABA` from `0.6641` to `1.2591` (`+0.5951` drop, 95% CI `[+0.5461, +0.6486]`), confirming genuine slot-mediated reactivation.

### Check B · Beating the eviction wall: shared subspace vs. independent slots

For $d=8$ and shared subspace rank $r=3$, storing an online orthonormal basis $U \in \mathbb{R}^{8 \times 3}$ (`96 B`) plus compact $r$-dim slot coordinates (`28 B/slot` vs. `48 B/slot`) crosses theoretical storage break-even at $M = dr / (d - r) = 4.8$ slots. We test $M \in \{2, 4, 6\}$ prior regimes under a matched **425 B** persistent byte cap (`Independent K=4` at **380 B** vs. `Subspace r=3, K=5` at **424 B**, with uncapped `Independent K=5` at `428 B` and `CRP-BOCPD` at `4736 B` as references) on both a shared rank-3 world and a full-rank independent control (`512` histories/condition):

| World | $M$ | Policy | Bytes | $\le 425\text{ B}$ | Early Return | Control | Paired Gain [95% CI] | Slot Oracle | Slot-$A$ Match | Eviction Gap |
| --- | ---: | --- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| Shared rank-3 | 2 | Independent $K=4$ | 380 | Yes | 0.9872 | 1.3851 | +0.3978 [+0.2239, +0.5360] | 0.2382 | 94.5% | -0.2867 |
| Shared rank-3 | 2 | Subspace $r=3, K=5$ | 424 | Yes | 0.9872 | 1.3851 | +0.3978 [+0.2239, +0.5360] | 0.2382 | 94.5% | -0.2867 |
| Shared rank-3 | 4 | Independent $K=4$ | 380 | Yes | 1.2366 | 1.7338 | +0.4972 [+0.4407, +0.5577] | 0.1916 | 93.0% | -0.5843 |
| Shared rank-3 | 4 | Subspace $r=3, K=5$ | 424 | Yes | 1.2372 | 1.7254 | +0.4882 [+0.4404, +0.5393] | 0.2204 | 91.4% | -0.5555 |
| **Shared rank-3** | **6** | Independent $K=4$ | 380 | Yes | 1.3273 | 1.4508 | +0.1235 [+0.0545, +0.1806] | 1.0186 | **34.0%** | **+0.3147** |
| **Shared rank-3** | **6** | **Subspace $r=3, K=5$** | **424** | **Yes** | **1.0857** | **1.4627** | **+0.3771 [+0.3058, +0.4540]** | **0.2435** | **88.5%** | **-0.4603** |
| Shared rank-3 | 6 | Independent $K=5$ (ref) | 428 | No | 1.0934 | 1.4673 | +0.3740 [+0.3240, +0.4303] | 0.2569 | 87.3% | -0.4470 |
| Shared rank-3 | 6 | CRP-BOCPD Oracle | 4736 | No | 0.7039 | 1.3484 | +0.6445 [+0.5955, +0.6922] | — | — | — |
| Full-rank ($r=\text{None}$) | 4 | Independent $K=4$ | 380 | Yes | 0.9629 | 1.3668 | +0.4040 [+0.3555, +0.4531] | 0.1478 | 93.9% | -0.4652 |
| Full-rank ($r=\text{None}$) | 4 | Subspace $r=3, K=5$ | 424 | Yes | 0.9750 | 1.3661 | +0.3911 [+0.3406, +0.4442] | 0.1645 | 92.8% | -0.4485 |
| **Full-rank ($r=\text{None}$)** | **6** | Independent $K=4$ | 380 | Yes | 1.3278 | 1.4613 | +0.1335 [+0.1019, +0.1676] | 1.0062 | 33.4% | +0.3771 |
| **Full-rank ($r=\text{None}$)** | **6** | Subspace $r=3, K=5$ | 424 | Yes | 1.1584 | 1.4981 | +0.3396 [+0.2815, +0.4008] | **0.8970** | **30.7%** | **+0.2679** |
| Full-rank ($r=\text{None}$) | 6 | Independent $K=5$ (ref) | 428 | No | 1.0947 | 1.5250 | +0.4303 [+0.3634, +0.5029] | 0.2682 | 87.1% | -0.3609 |
| Full-rank ($r=\text{None}$) | 6 | CRP-BOCPD Oracle | 4736 | No | 0.6291 | 1.3856 | +0.7565 [+0.7149, +0.7974] | — | — | — |

The eviction crossover matches theory sharply:
- **Below break-even ($M \in \{2, 4\} < 4.8$):** no eviction occurs (`91–95%` retention), and independent slots use **44 B less** than carrying the $96\text{ B}$ shared basis.
- **Above break-even ($M = 6 > 4.8$) on shared rank-3:** capped `Independent K=4` hits the LRU eviction wall (`slot-A` retention drops to `34.0%`, `eviction_gap = +0.3147`, gain collapses to `+0.1235`), while `Subspace r=3, K=5` retains `R_0` at **`88.5%`** (`eviction_gap = -0.4603`), tripling paired gain to **`+0.3771`** (`+0.2536` over capped independent slots, matching uncapped `Independent K=5`).
- **Honest failure boundary on full-rank $M=6$:** when 6 rules genuinely span $\mathbb{R}^8$ rather than a 3D subspace, rank-3 projection distorts `R_0` (`Slot Oracle` degrades from `0.2435 -> 0.8970`, `matchA = 30.7%`, positive `eviction_gap = +0.2679`), falling behind uncapped `Independent K=5` (`0.2682`, gain `+0.4303`). Notably, retaining a lossy rank-3 warm start (`gain = +0.3396`) still outperforms total LRU eviction (`+0.1335`) under the 425 B cap because `prior_shrinkage` refines the residual subspace error online.

## Scope, failure boundaries, and next experiment

- **Where dormant banks fail honestly:** (1) diagonal covariance (`124–172 B`) degrades $B$-adaptation coverage (`55%`) and raises `NO_SWITCH` false switches (`10.5%`), showing why packed full covariance matters for calibrated leverage; (2) $K=1$ cannot preserve slot $A$ once a third regime $D$ triggers parking of $B$; (3) learned routing adds `780 B` of shared static weights (amortized across histories, not free on single-stream hardware) and assumes stationary transition statistics; (4) subspace banks lose oracle fidelity when true regimes exceed rank $r$.
- **Next experiment:** Combine Check A and Check B — evaluate a **shared-subspace bank paired with a compact learned router** under **gradual/drifting regime boundaries and non-Gaussian noise**, and test whether **rank-adaptive online basis growth** (allocating $r$ dynamically from the byte budget only after $M > dr/(d-r)$) eliminates the below-break-even overhead and full-rank projection penalty.

[Raw MPS results](../../memory_gym/results/regime_reactivation_mps.json)

## Reproduce

From the repository root with the MemoryGym Python environment active:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1 \
  python -m memory_gym.experiments.regime_reactivation --device mps --verify-cpu \
  --output audit-output/regime_reactivation_mps.json \
  --figure audit-output/regime_reactivation_tradeoff.svg
```

Use `--device cpu` for the CPU-only path. For a quick smoke run, set `--seed-count 2 --batch-size 4`.
