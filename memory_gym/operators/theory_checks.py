"""Phase 02 Mathematical Theory Verification Suite.

Verifies the six foundational theorems / identities of differentiable memory:
1. programmable_associative_memory: Context A vs B reprogramming at beta=6.0
2. tied_vs_decoupled_rotation: Tied K=V symmetric PSD vs Decoupled exact 90-deg rotation
3. softmax_potential_and_jacobian: Tied grad Phi(q) & symmetric PSD Jacobian beta*Cov(k,k)
   vs Decoupled non-symmetric Jacobian beta*Cov(v,k)
4. linear_attention_is_gd: Linear attention == 1-step GD on zero-init linear regression
5. additive_vs_delta_rewriting: Unit-key overwrite error (2.0 vs 0.0) + non-orthogonal
   key interference sweep across rho in [0, 0.25, 0.5, 0.75, 0.9]
6. ridge_regression_whitening: On correlated keys (rho=0.85, N=8, d=8), Hebbian VK^T
   suffers severe crosstalk while Test-Time Ridge Regression V K^T (K K^T + lambda I)^-1
   recovers all associations to < 1e-2 error.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from memory_gym.operators.attention import SoftmaxAttentionMemory, TiedKVAttentionMemory
from memory_gym.operators.fast_weights import DeltaRuleMemory, LinearAttentionMemory


def check_programmable_associative_memory() -> Dict[str, Any]:
    """Check 1: Same fixed SoftmaxAttentionMemory reprogrammed solely by Context A vs B."""
    beta = 6.0
    op = SoftmaxAttentionMemory(key_dim=3, value_dim=2, beta=beta)

    keys = torch.eye(3, dtype=torch.float64).unsqueeze(0)  # DAX, BLIK, ZORP
    apple = torch.tensor([1.0, 0.0], dtype=torch.float64)
    banana = torch.tensor([-0.5, math.sqrt(3.0) / 2.0], dtype=torch.float64)
    mango = torch.tensor([-0.5, -math.sqrt(3.0) / 2.0], dtype=torch.float64)

    # Context A: DAX->Apple, BLIK->Banana, ZORP->Mango
    vals_a = torch.stack([apple, banana, mango], dim=0).unsqueeze(0)
    # Context B: DAX->Mango, BLIK->Apple, ZORP->Banana
    vals_b = torch.stack([mango, apple, banana], dim=0).unsqueeze(0)

    out_a, _, _ = op.run_episode(keys, vals_a, keys)
    out_b, _, _ = op.run_episode(keys, vals_b, keys)

    err_a = (out_a[0] - vals_a[0]).norm(dim=-1)
    err_b = (out_b[0] - vals_b[0]).norm(dim=-1)
    max_err_a = float(err_a.max().item())
    max_err_b = float(err_b.max().item())
    dax_shift = float((out_a[0, 0] - out_b[0, 0]).norm().item())

    # Exact theoretical top-1 attention weight at beta=6.0 for 3 orthonormal keys
    expected_top_weight = math.exp(beta) / (math.exp(beta) + 2.0)

    passed = (
        max_err_a < 1e-2
        and max_err_b < 1e-2
        and dax_shift > 1.7
        and expected_top_weight > 0.995
    )

    return {
        "name": "programmable_associative_memory",
        "passed": bool(passed),
        "metrics": {
            "beta": beta,
            "expected_top_weight": float(expected_top_weight),
            "context_a_max_l2_error": max_err_a,
            "context_b_max_l2_error": max_err_b,
            "dax_context_a_vec": [float(x) for x in out_a[0, 0].tolist()],
            "dax_context_b_vec": [float(x) for x in out_b[0, 0].tolist()],
            "dax_output_shift_l2": dax_shift,
        },
        "summary": (
            f"Fixed SoftmaxAttentionMemory (beta={beta}) maps DAX->Apple in Context A "
            f"(max L2 err={max_err_a:.5f}) and DAX->Mango in Context B "
            f"(max L2 err={max_err_b:.5f}); output shift={dax_shift:.4f} with zero weight updates."
        ),
    }


def check_tied_vs_decoupled_rotation() -> Dict[str, Any]:
    """Check 2: Tied K=V is symmetric PSD and cannot represent a 90-deg rotation R,
    whereas Decoupled K,V represents R exactly."""
    R = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    keys = torch.eye(2, dtype=torch.float64).unsqueeze(0)  # e1, e2
    values = torch.matmul(keys, R.T)  # (R e1, R e2) = ([0, 1], [-1, 0])

    theta = math.radians(35.0)
    query = torch.tensor([[[math.cos(theta), math.sin(theta)]]], dtype=torch.float64)
    target = torch.matmul(query, R.T)

    tied_op = TiedKVAttentionMemory(key_dim=2, value_dim=2, mode="linear")
    dec_op = LinearAttentionMemory(key_dim=2, value_dim=2, eta=1.0, normalize_keys=False)

    tied_out, M_tied_b, _ = tied_op.run_episode(keys, values, query)
    dec_out, M_dec_b, _ = dec_op.run_episode(keys, values, query)

    M_tied = M_tied_b[0]
    M_dec = M_dec_b[0]

    tied_sym_err = float((M_tied - M_tied.T).norm().item())
    tied_min_eig = float(torch.linalg.eigvalsh(0.5 * (M_tied + M_tied.T)).min().item())
    tied_matrix_err = float((M_tied - R).norm().item())
    tied_query_err = float((tied_out - target).norm().item())

    dec_matrix_err = float((M_dec - R).norm().item())
    dec_skew_err = float((M_dec + M_dec.T).norm().item())
    dec_query_err = float((dec_out - target).norm().item())

    # Fundamental symmetric-approximation lower bound: ||S - R||_F >= ||R||_F = sqrt(2)
    symmetric_lower_bound = math.sqrt(2.0)

    passed = (
        tied_sym_err < 1e-12
        and tied_min_eig >= -1e-12
        and tied_matrix_err >= symmetric_lower_bound - 1e-6
        and dec_matrix_err < 1e-12
        and dec_skew_err < 1e-12
        and dec_query_err < 1e-12
    )

    return {
        "name": "tied_vs_decoupled_rotation",
        "passed": bool(passed),
        "metrics": {
            "tied_symmetry_residual": tied_sym_err,
            "tied_min_eigenvalue": tied_min_eig,
            "tied_rotation_frobenius_error": tied_matrix_err,
            "tied_query_35deg_l2_error": tied_query_err,
            "symmetric_frobenius_lower_bound": symmetric_lower_bound,
            "decoupled_rotation_frobenius_error": dec_matrix_err,
            "decoupled_skew_symmetry_residual": dec_skew_err,
            "decoupled_query_35deg_l2_error": dec_query_err,
        },
        "summary": (
            f"Tied K=V forms symmetric PSD M (min eig={tied_min_eig:.3f}, "
            f"||M-R||_F={tied_matrix_err:.4f} >= sqrt(2)); Decoupled K,V recovers exact 90-deg "
            f"rotation R (||M-R||_F={dec_matrix_err:.2e}, query err={dec_query_err:.2e})."
        ),
    }


def check_softmax_potential_and_jacobian() -> Dict[str, Any]:
    """Check 3: Softmax tied retrieval is grad_q Phi(q) with symmetric PSD Jacobian
    beta * Cov_alpha(k, k), while decoupled softmax has non-symmetric Jacobian beta * Cov_alpha(v, k)."""
    gen = torch.Generator().manual_seed(42)
    N, d = 5, 4
    beta = 2.5

    K = torch.randn((N, d), generator=gen, dtype=torch.float64)
    V = torch.randn((N, d), generator=gen, dtype=torch.float64)
    q = torch.randn((d,), generator=gen, dtype=torch.float64).requires_grad_(True)

    # 1. Potential Phi(q) = (1/beta) * logsumexp(beta * K q)
    def phi_fn(q_vec: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(beta * (K @ q_vec), dim=0) / beta

    phi_val = phi_fn(q)
    grad_phi = torch.autograd.grad(phi_val, q, create_graph=True)[0]

    tied_op = TiedKVAttentionMemory(key_dim=d, value_dim=d, beta=beta, mode="softmax")
    tied_state = tied_op.write_sequence(K.unsqueeze(0), K.unsqueeze(0))

    def tied_retrieve_fn(q_vec: torch.Tensor) -> torch.Tensor:
        return tied_op.retrieve(tied_state, q_vec.unsqueeze(0)).squeeze(0)

    y_tied = tied_retrieve_fn(q)
    grad_phi_residual = float((grad_phi - y_tied).norm().item())

    # Autograd Jacobian of tied retrieval
    J_tied_auto = torch.autograd.functional.jacobian(tied_retrieve_fn, q.detach())

    # Analytical covariance beta * Cov_alpha(k, k)
    with torch.no_grad():
        alpha = F.softmax(beta * (K @ q.detach()), dim=0)
        k_bar = (alpha.unsqueeze(-1) * K).sum(dim=0)
        cov_kk = (
            alpha.unsqueeze(-1).unsqueeze(-1) * torch.einsum("ni,nj->nij", K, K)
        ).sum(dim=0) - torch.outer(k_bar, k_bar)
        J_tied_analytic = beta * cov_kk

    tied_jac_residual = float((J_tied_auto - J_tied_analytic).norm().item())
    tied_jac_sym_err = float((J_tied_auto - J_tied_auto.T).norm().item())
    tied_jac_min_eig = float(torch.linalg.eigvalsh(0.5 * (J_tied_auto + J_tied_auto.T)).min().item())

    # 2. Decoupled softmax Jacobian = beta * Cov_alpha(v, k) (non-symmetric)
    dec_op = SoftmaxAttentionMemory(key_dim=d, value_dim=d, beta=beta)
    dec_state = dec_op.write_sequence(K.unsqueeze(0), V.unsqueeze(0))

    def dec_retrieve_fn(q_vec: torch.Tensor) -> torch.Tensor:
        return dec_op.retrieve(dec_state, q_vec.unsqueeze(0)).squeeze(0)

    J_dec_auto = torch.autograd.functional.jacobian(dec_retrieve_fn, q.detach())
    with torch.no_grad():
        v_bar = (alpha.unsqueeze(-1) * V).sum(dim=0)
        cov_vk = (
            alpha.unsqueeze(-1).unsqueeze(-1) * torch.einsum("ni,nj->nij", V, K)
        ).sum(dim=0) - torch.outer(v_bar, k_bar)
        J_dec_analytic = beta * cov_vk

    dec_jac_residual = float((J_dec_auto - J_dec_analytic).norm().item())
    dec_jac_asym = float((J_dec_auto - J_dec_auto.T).norm().item())

    passed = (
        grad_phi_residual < 1e-10
        and tied_jac_residual < 1e-10
        and tied_jac_sym_err < 1e-10
        and tied_jac_min_eig >= -1e-10
        and dec_jac_residual < 1e-10
        and dec_jac_asym > 0.1
    )

    return {
        "name": "softmax_potential_and_jacobian",
        "passed": bool(passed),
        "metrics": {
            "grad_phi_residual": grad_phi_residual,
            "tied_jacobian_cov_residual": tied_jac_residual,
            "tied_jacobian_symmetry_residual": tied_jac_sym_err,
            "tied_jacobian_min_eigenvalue": tied_jac_min_eig,
            "decoupled_jacobian_cov_residual": dec_jac_residual,
            "decoupled_jacobian_asymmetry_norm": dec_jac_asym,
        },
        "summary": (
            f"Tied softmax matches grad Phi(q) (err={grad_phi_residual:.2e}) with symmetric PSD "
            f"Jacobian beta*Cov(k,k) (err={tied_jac_residual:.2e}, min eig={tied_jac_min_eig:.4f}); "
            f"Decoupled Jacobian matches beta*Cov(v,k) (err={dec_jac_residual:.2e}) and is "
            f"non-symmetric (||J-J^T||_F={dec_jac_asym:.4f})."
        ),
    }


def check_linear_attention_is_gd() -> Dict[str, Any]:
    """Check 4: Linear attention output equals 1-step gradient descent on zero-init linear regression."""
    gen = torch.Generator().manual_seed(7)
    N, M, d_k, d_v = 10, 4, 6, 5
    eta = 0.25

    K = torch.randn((N, d_k), generator=gen, dtype=torch.float64)
    V = torch.randn((N, d_v), generator=gen, dtype=torch.float64)
    Q = torch.randn((M, d_k), generator=gen, dtype=torch.float64)

    # 1-step GD from W_0 = 0 on L(W) = 0.5 * sum_t ||W k_t - v_t||^2
    W0 = torch.zeros((d_v, d_k), dtype=torch.float64, requires_grad=True)
    preds0 = K @ W0.T
    loss = 0.5 * ((preds0 - V) ** 2).sum()
    (grad_W,) = torch.autograd.grad(loss, W0)
    W1 = (W0 - eta * grad_W).detach()
    Y_gd = Q @ W1.T

    lin_op = LinearAttentionMemory(key_dim=d_k, value_dim=d_v, eta=eta, normalize_keys=False)
    Y_lin, M_lin, _ = lin_op.run_episode(K.unsqueeze(0), V.unsqueeze(0), Q.unsqueeze(0))

    weight_diff = float((W1 - M_lin[0]).norm().item())
    output_diff = float((Y_gd - Y_lin[0]).norm().item())

    passed = weight_diff < 1e-12 and output_diff < 1e-12

    return {
        "name": "linear_attention_is_gd",
        "passed": bool(passed),
        "metrics": {
            "eta": eta,
            "num_writes": N,
            "weight_matrix_frobenius_diff": weight_diff,
            "query_output_frobenius_diff": output_diff,
        },
        "summary": (
            f"LinearAttentionMemory (eta={eta}) is algebraically identical to 1-step GD "
            f"from W_0=0 on squared error (||W_1 - M||_F={weight_diff:.2e}, "
            f"||Y_GD - Y_lin||_F={output_diff:.2e})."
        ),
    }


def check_additive_vs_delta_rewriting() -> Dict[str, Any]:
    """Check 5: Unit-key overwrite error (2.0 vs 0.0) and non-orthogonal key interference sweep."""
    # Part A: Single unit-key overwrite
    # ||v_old||_2 = 2.0 => additive error ||(v_old + v_new) - v_new||_2 = 2.0, delta error = 0.0
    k = torch.tensor([[[1.0, 0.0]]], dtype=torch.float64)
    v_old = torch.tensor([[[2.0, 0.0]]], dtype=torch.float64)
    v_new = torch.tensor([[[0.0, 2.0]]], dtype=torch.float64)

    write_k = torch.cat([k, k], dim=1)
    write_v = torch.cat([v_old, v_new], dim=1)

    add_op = LinearAttentionMemory(key_dim=2, value_dim=2, eta=1.0, normalize_keys=False)
    delta_op = DeltaRuleMemory(key_dim=2, value_dim=2, eta=1.0, normalize_keys=True)

    y_add, _, _ = add_op.run_episode(write_k, write_v, k)
    y_delta, _, _ = delta_op.run_episode(write_k, write_v, k)

    add_overwrite_err = float((y_add - v_new).norm().item())
    delta_overwrite_err = float((y_delta - v_new).norm().item())

    # Part B: Non-orthogonal key interference sweep across rho in [0, 0.25, 0.5, 0.75, 0.9]
    rhos = [0.0, 0.25, 0.5, 0.75, 0.9]
    interference_sweep: List[Dict[str, float]] = []
    v1_old = torch.tensor([1.0, 0.0], dtype=torch.float64)
    v2 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    v1_new = torch.tensor([-1.0, 0.0], dtype=torch.float64)

    for rho in rhos:
        k1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
        k2 = torch.tensor([rho, math.sqrt(max(0.0, 1.0 - rho * rho))], dtype=torch.float64)

        wk = torch.stack([k1, k2, k1], dim=0).unsqueeze(0)
        wv = torch.stack([v1_old, v2, v1_new], dim=0).unsqueeze(0)
        qk = torch.stack([k1, k2], dim=0).unsqueeze(0)

        out_add, _, _ = add_op.run_episode(wk, wv, qk)
        out_delta, _, _ = delta_op.run_episode(wk, wv, qk)

        interference_sweep.append(
            {
                "rho": float(rho),
                "additive_edited_error": float((out_add[0, 0] - v1_new).norm().item()),
                "additive_untouched_error": float((out_add[0, 1] - v2).norm().item()),
                "delta_edited_error": float((out_delta[0, 0] - v1_new).norm().item()),
                "delta_untouched_error": float((out_delta[0, 1] - v2).norm().item()),
            }
        )

    delta_untouched_errs = [row["delta_untouched_error"] for row in interference_sweep]
    monotonic_interference = all(
        delta_untouched_errs[i] <= delta_untouched_errs[i + 1] + 1e-12
        for i in range(len(delta_untouched_errs) - 1)
    )
    delta_edited_all_zero = all(row["delta_edited_error"] < 1e-6 for row in interference_sweep)

    passed = (
        abs(add_overwrite_err - 2.0) < 1e-6
        and delta_overwrite_err < 1e-6
        and interference_sweep[0]["delta_untouched_error"] < 1e-6
        and delta_edited_all_zero
        and monotonic_interference
        and delta_untouched_errs[-1] > 0.5
    )

    return {
        "name": "additive_vs_delta_rewriting",
        "passed": bool(passed),
        "metrics": {
            "unit_key_additive_overwrite_error": add_overwrite_err,
            "unit_key_delta_overwrite_error": delta_overwrite_err,
            "interference_sweep": interference_sweep,
        },
        "summary": (
            f"Unit-key overwrite L2 error: Additive={add_overwrite_err:.4f} vs "
            f"DeltaRule={delta_overwrite_err:.2e}. Across rho in {rhos}, DeltaRule keeps "
            f"edited error ~0.0 while untouched interference rises monotonically from "
            f"{delta_untouched_errs[0]:.2e} (rho=0) to {delta_untouched_errs[-1]:.4f} (rho=0.9)."
        ),
    }


def check_ridge_regression_whitening() -> Dict[str, Any]:
    """Check 6: On strongly correlated keys (rho=0.85, N=8, d=8), Hebbian VK^T suffers
    severe crosstalk while Test-Time Ridge Regression V K^T (K K^T + lambda I)^-1
    whitens the key Gram matrix and recovers all associations to < 1e-2 error."""
    rho = 0.85
    N, d = 8, 8
    ridge = 1e-4

    # Construct exact equicorrelated unit keys K_cols (d x N) with K_cols^T K_cols = G
    G = (1.0 - rho) * torch.eye(N, dtype=torch.float64) + rho * torch.ones((N, N), dtype=torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(G)
    K_cols = eigvecs @ torch.diag(torch.sqrt(eigvals)) @ eigvecs.T  # (d, N), columns are keys k_i
    K_rows = K_cols.T  # (N, d)

    gen = torch.Generator().manual_seed(123)
    V_rows = torch.randn((N, d), generator=gen, dtype=torch.float64)
    V_rows = V_rows / V_rows.norm(dim=-1, keepdim=True)
    V_cols = V_rows.T  # (d, N), columns are values v_i

    # Verify pairwise cosine similarity equals rho
    gram = K_rows @ K_rows.T
    off_diag = gram[~torch.eye(N, dtype=torch.bool)]
    mean_off_diag_cos = float(off_diag.mean().item())

    # 1. Hebbian / Linear Attention: M_hebb = V_cols @ K_cols^T
    lin_op = LinearAttentionMemory(key_dim=d, value_dim=d, eta=1.0, normalize_keys=False)
    y_hebb, _, _ = lin_op.run_episode(K_rows.unsqueeze(0), V_rows.unsqueeze(0), K_rows.unsqueeze(0))
    hebb_l2_errs = (y_hebb[0] - V_rows).norm(dim=-1)
    hebb_mean_l2 = float(hebb_l2_errs.mean().item())
    hebb_max_l2 = float(hebb_l2_errs.max().item())

    # 2. Closed-form Test-Time Ridge Regression: M_ridge = V_cols K_cols^T (K_cols K_cols^T + lambda I)^-1
    eye_d = torch.eye(d, dtype=torch.float64)
    M_ridge = V_cols @ K_cols.T @ torch.linalg.inv(K_cols @ K_cols.T + ridge * eye_d)
    y_ridge = (M_ridge @ K_cols).T
    ridge_l2_errs = (y_ridge - V_rows).norm(dim=-1)
    ridge_mean_l2 = float(ridge_l2_errs.mean().item())
    ridge_max_l2 = float(ridge_l2_errs.max().item())

    # 3. Verify online Sherman-Morrison RLS equals closed-form Ridge Regression
    M_online = torch.zeros((d, d), dtype=torch.float64)
    P = eye_d / ridge
    for i in range(N):
        ki = K_rows[i]
        vi = V_rows[i]
        Pk = P @ ki
        gain = Pk / (1.0 + torch.dot(ki, Pk))
        err = vi - M_online @ ki
        M_online = M_online + torch.outer(err, gain)
        P = P - torch.outer(gain, Pk)
    online_vs_closed_diff = float((M_online - M_ridge).norm().item())

    passed = (
        abs(mean_off_diag_cos - rho) < 1e-10
        and hebb_mean_l2 > 1.0
        and ridge_max_l2 < 1e-2
        and online_vs_closed_diff < 1e-9
    )

    return {
        "name": "ridge_regression_whitening",
        "passed": bool(passed),
        "metrics": {
            "rho": rho,
            "num_pairs": N,
            "dim": d,
            "ridge": ridge,
            "mean_off_diag_cosine": mean_off_diag_cos,
            "hebbian_mean_l2_error": hebb_mean_l2,
            "hebbian_max_l2_error": hebb_max_l2,
            "ridge_mean_l2_error": ridge_mean_l2,
            "ridge_max_l2_error": ridge_max_l2,
            "online_rls_vs_closed_form_diff": online_vs_closed_diff,
        },
        "summary": (
            f"On {N} equicorrelated keys (rho={rho}, d={d}): Hebbian VK^T suffers severe "
            f"crosstalk (mean L2 err={hebb_mean_l2:.4f}, max={hebb_max_l2:.4f}), while "
            f"Test-Time Ridge Regression (lambda={ridge}) whitens the Gram matrix to "
            f"max L2 err={ridge_max_l2:.2e} (online RLS match={online_vs_closed_diff:.2e})."
        ),
    }


def run_all_theory_checks() -> Dict[str, Any]:
    """Execute all 6 Phase 02 theory checks and return structured verification summary."""
    checks = [
        check_programmable_associative_memory(),
        check_tied_vs_decoupled_rotation(),
        check_softmax_potential_and_jacobian(),
        check_linear_attention_is_gd(),
        check_additive_vs_delta_rewriting(),
        check_ridge_regression_whitening(),
    ]
    num_passed = sum(1 for c in checks if c["passed"])
    return {
        "all_passed": num_passed == len(checks),
        "num_passed": num_passed,
        "num_total": len(checks),
        "checks": checks,
    }
