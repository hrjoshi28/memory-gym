# Mathematical Foundations of MemoryGym

This document formalizes the mathematical framework, exact theorems (verified numerically in [`memory_gym/operators/theory_checks.py`](memory_gym/operators/theory_checks.py)), and architectural principles investigated in MemoryGym.

---

## 1. Unified 5-Operation Streaming Memory Abstraction

Every causal sequence-processing architecture—attention, linear attention, delta rules, state-space models, online regressors, and hybrid Memory-MoE systems—is instantiated in [`memory_gym/core.py`](memory_gym/core.py) through five conceptual roles (following Tan et al., 2026):

$$
\begin{aligned}
M_t &= U_\theta(M_{t-1}, (k_t, v_t)) && \text{(Update into Representation } M_t\text{)} \\
C_t &= A_\theta(q_t, M_t) && \text{(Access / Candidate Selection)} \\
r_t &= R_\theta(q_t, C_t) && \text{(Readout / Decoding)} \\
o_t &= I_\theta(r_t, q_t) && \text{(Integration)}
\end{aligned}
$$

For compositional reasoning (M6), memory supports iterative multi-hop readout:

$$
q^{(h+1)} = \operatorname{norm}\!\Big(I\big(R(q^{(h)}, A(q^{(h)}, M_T)),\, q^{(h)}\big)\Big), \qquad h = 0, \dots, H-1.
$$

---

## 2. Six Foundational Theorems (Phase 02 Verification Suite)

### Theorem 1 — Context-Programmable Hetero-Associative Memory
With orthogonal key addresses $k_1, \dots, k_n \in \mathbb{R}^{d_k}$ and independent value vectors $v_1, \dots, v_n \in \mathbb{R}^{d_v}$, fixed-parameter softmax retrieval

$$
y(q) = \sum_{j=1}^n \frac{\exp(\beta q^\top k_j)}{\sum_{\ell=1}^n \exp(\beta q^\top k_\ell)} v_j
$$

realizes an arbitrary mapping $k_i \mapsto v_i$ to within $O(n e^{-\beta})$ without updating any model parameters $\theta$. Rebinding keys to new values in context reprograms the operator at inference time.

### Theorem 2 — Tied ($K=V$) vs. Decoupled ($K \neq V$) Linear Operator Expressivity
Unnormalized tied memory constructs the auto-associative operator

$$
M_{\text{tied}} = \sum_{j=1}^n v_j v_j^\top,
$$

which is necessarily **symmetric** ($M^\top = M$) and **positive semidefinite** ($q^\top M q = \sum_j (q^\top v_j)^2 \ge 0$). Consequently, $M_{\text{tied}}$ cannot represent skew-symmetric transformations such as the $90^\circ$ planar rotation $R = \begin{bmatrix}0 & -1 \\ 1 & 0\end{bmatrix}$; for *any* symmetric matrix $S$, $\|S - R\|_F^2 = \|S\|_F^2 + \|R\|_F^2 \ge \|R\|_F^2 = 2$.

Decoupling keys and values yields the hetero-associative operator $M_{\text{dec}} = \sum_j v_j k_j^\top$, which spans all $\mathbb{R}^{d_v \times d_k}$ and constructs $R$ exactly from two orthogonal pairs.

### Theorem 3 — Softmax Potential Function & Covariance vs. Cross-Covariance Jacobians
For tied softmax attention $f_{\text{tied}}(q) = \sum_j \alpha_j(q) k_j$ with $\alpha_j(q) = \operatorname{softmax}_j(\beta q^\top k_j)$ and $\beta > 0$:

$$
\Phi(q) = \frac{1}{\beta}\log\sum_{j=1}^n e^{\beta q^\top k_j} \implies \nabla_q \Phi(q) = f_{\text{tied}}(q), \qquad J_{f_{\text{tied}}}(q) = \beta \operatorname{Cov}_\alpha(k, k) \succeq 0.
$$

Thus tied softmax is strictly the gradient of a convex scalar potential with a symmetric PSD Jacobian. With decoupled keys and values $f_{\text{dec}}(q) = \sum_j \alpha_j(q) v_j$, the Jacobian generalizes to a (generally non-symmetric, potentially rectangular) cross-covariance:

$$
J_{f_{\text{dec}}}(q) = \beta \operatorname{Cov}_\alpha(v, k).
$$

### Theorem 4 — Linear Attention as 1-Step Gradient Descent
Minimizing $\mathcal{L}(W) = \frac{1}{2}\sum_{j=1}^n \|W k_j - v_j\|_2^2$ from $W_0 = 0$ via one gradient descent step with learning rate $\eta$ yields

$$
W_1 = W_0 - \eta \nabla_W \mathcal{L}(W_0) = \eta \sum_{j=1}^n v_j k_j^\top = M_{\text{linear}}.
$$

### Theorem 5 — Additive Interference vs. Delta-Rule Directional Projection
Overwriting a stored unit key $k$ from $v_{\text{old}}$ to $v_{\text{new}}$ yields:
- **Additive memory:** $M k = v_{\text{old}} + v_{\text{new}}$ (error $\|v_{\text{old}}\|_2$).
- **Delta rule (unbiased NLMS):**

$$
M_t = M_{t-1} + \frac{\eta}{\|k_t\|_2^2 + \epsilon}(v_t - M_{t-1} k_t) k_t^\top = M_{t-1}\!\left(I - \frac{\eta k_t k_t^\top}{\|k_t\|_2^2 + \epsilon}\right) + \frac{\eta v_t k_t^\top}{\|k_t\|_2^2 + \epsilon}.
$$

At $\eta = 1$, $I - \hat{k}_t \hat{k}_t^\top$ orthogonally projects out the prior response along $k_t$ before writing $v_t$, achieving zero overwrite error on orthogonal keys—while inducing predictable collateral interference proportional to $(k_i^\top k_j)^2$ on correlated keys.

### Theorem 6 — Test-Time Ridge Regression & Online Geometry Whitening
When keys $K = [k_1, \dots, k_n]$ are strongly correlated ($\rho \to 1$), Hebbian accumulation $M_{\text{Hebb}} = V K^\top$ suffers $O(\rho n)$ crosstalk. Solving the ridge-regularized test-time regression problem

$$
M^* = \arg\min_M \sum_{j=1}^n \|M k_j - v_j\|_2^2 + \lambda \|M\|_F^2 = V K^\top (K K^\top + \lambda I)^{-1}
$$

whitens the key Gram geometry. Using the Sherman–Morrison identity with inverse covariance $P_t = (K_t K_t^\top + \lambda I)^{-1}$ (and optional exponential forgetting $\gamma \in (0, 1]$ for non-stationary rule shifts):

$$
P_{\text{scaled}} = \gamma^{-1} P_{t-1}, \qquad g_t = \frac{P_{\text{scaled}} k_t}{1 + k_t^\top P_{\text{scaled}} k_t}, \qquad M_t = M_{t-1} + (v_t - M_{t-1} k_t) g_t^\top, \qquad P_t = P_{\text{scaled}} - g_t (P_{\text{scaled}} k_t)^\top.
$$

Notice that $g_t \propto P_{\text{scaled}} k_t$ naturally **decouples the erase/update direction from the raw write key $k_t$**, rotating the update into the whitened subspace orthogonal to previously stored correlated keys!

---

## 3. Structural + Episodic Consolidation Hypothesis

We model observations as a shared predictable generating law plus unpredictable observation-specific residuals:

$$
v_t = f_{\text{struct}}(k_t) + \epsilon_t, \qquad M = M_{\text{structural}} + M_{\text{episodic}}.
$$

Our Phase 04 & 05 ablations establish that naive hybridization fails without three coupled mechanisms:

1. **Robust Huber Outlier Gating:** Downweighting high-residual observations during $M_{\text{structural}}$ updates prevents arbitrary exceptions from corrupting the structural law (without Huber gating, OOD MSE degrades $5.3\times$).
2. **Exact Online Residual Drift Correction & Consolidation:** Whenever $M_{\text{structural}}$ updates from $f_{t-1}$ to $f_t$, stored episodic residuals must be drift-corrected:

$$
\epsilon_i \leftarrow \epsilon_i - \bigl(f_t(k_i) - f_{t-1}(k_i)\bigr),
$$

preserving the exact invariant $f_t(k_i) + \epsilon_i = v_i$ and automatically pruning episodic slots whose residuals fall below threshold as the structural model converges (without drift correction, exception MSE degrades $6.2\times$).
3. **Confidence-Gated Episodic Access:** Gating episodic readout by $g(q) = \sigma\!\big(20(\max_i \cos(q, k_i) - \tau_{\text{match}})\big)$ prevents stored exceptions from polluting unseen OOD structural extrapolation (without gating, OOD MSE degrades $10\times$).

---

## 4. Information-Theoretic Evaluation & the Central Thesis

### Dual Continuous Capacity Bounds
For continuous vector targets $V$, we strictly separate:
- **Uncalibrated Rate–Distortion Lower Bound:** $R_{\text{RD}} = N_{\text{eff}} \sum_{d=1}^{d_v} \frac{1}{2}\log_2\!\big(\max(1, \operatorname{Var}(V_d)/\operatorname{MSE}_d)\big)$ (penalizes amplitude/scale distortion).
- **Scale-Invariant Linearly Recoverable Mutual Information:** $I_{\text{MI}} = N_{\text{eff}} \sum_{d=1}^{d_v} -\frac{1}{2}\log_2\!\big(\max(\epsilon, 1 - r_d^2)\big)$ with $r_d = \operatorname{Corr}(V_d, \hat{V}_d)$ (invariant to trivial scalar rescaling).

For independent uniform $b$-bit targets the source entropy is $H(V\mid K)=Nb$. The discrete benchmark reports Fano-style bit estimates from empirical recall. The sweep rounds and rescales floating-point states on an adaptive grid. The nominal budget omits the state-dependent scale, and key and value dimensions vary. The later packed-capacity study checks physical byte budgets. [Physical packed-capacity study](docs/research/MEMORY_POWER.md)

### Prediction Proxies & Amortized Compute
To directly measure whether a memory transforms experience into simpler, cheaper, and more generalizable future computation, Phase 05 tracks:
- **Seen and unseen prediction proxies:** Compare the readout scores on these two query subsets and report their ratio. The seen and unseen bit scores compare predictions with targets on each subset. Continuous scores sum per-coordinate Gaussian correlation proxies, which can double-count dependent outputs.
- **Amortized Query-Time Compute:** FLOPs per future query as history length $T \to \infty$, contrasting $O(T)$ explicit retrieval against $O(1)$ compiled structural rules.
