"""Rigorous information-theoretic and performance evaluation metrics for MemoryGym."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from memory_gym.core import Episode, MemoryCost

_EPS = 1e-8
_LN2 = math.log(2.0)


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _resolve_class_prototypes(
    episode: Episode, device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    """Return (C, d_v) class prototype matrix for discrete episodes."""
    if not episode.metadata.is_discrete or episode.metadata.num_classes is None:
        return None
    extra_proto = episode.metadata.extra.get("class_prototypes")
    if isinstance(extra_proto, torch.Tensor):
        return extra_proto.to(device=device, dtype=dtype)

    if episode.query_labels is None:
        return None

    num_classes = int(episode.metadata.num_classes)
    value_dim = int(episode.query_targets.shape[-1])
    prototypes = torch.zeros((num_classes, value_dim), device=device, dtype=dtype)
    labels_flat = episode.query_labels.to(device=device).reshape(-1)
    targets_flat = episode.query_targets.to(device=device, dtype=dtype).reshape(-1, value_dim)
    for c in range(num_classes):
        idx = labels_flat == c
        if idx.any():
            prototypes[c] = targets_flat[idx].mean(dim=0)
    return prototypes


def _compute_per_query_correct(
    preds: torch.Tensor,
    targets: torch.Tensor,
    episode: Episode,
) -> torch.Tensor:
    """Compute boolean (B, T_q) nearest-prototype recall correctness."""
    batch_size, num_queries, _ = preds.shape

    if episode.metadata.is_discrete and episode.query_labels is not None:
        prototypes = _resolve_class_prototypes(episode, device=preds.device, dtype=preds.dtype)
        if prototypes is not None:
            dists = torch.cdist(preds, prototypes.unsqueeze(0).expand(batch_size, -1, -1))
            pred_cls = dists.argmin(dim=-1)
            return pred_cls == episode.query_labels.to(device=preds.device)

    # Multi-byte quantized discrete PAM mode (e.g. generate_m1_shannon_cliff with value_bits > 8)
    pam_tables = episode.metadata.extra.get("pam_tables")
    query_coord_labels = episode.metadata.extra.get("query_coord_labels")
    if (
        episode.metadata.is_discrete
        and isinstance(pam_tables, list)
        and isinstance(query_coord_labels, torch.Tensor)
    ):
        q_labels = query_coord_labels.to(device=preds.device)
        all_match = torch.ones((batch_size, num_queries), device=preds.device, dtype=torch.bool)
        for j, table in enumerate(pam_tables):
            tbl = table.to(device=preds.device, dtype=preds.dtype)
            if tbl.numel() <= 1:
                continue
            pred_idx = (preds[..., j].unsqueeze(-1) - tbl.view(1, 1, -1)).abs().argmin(dim=-1)
            all_match = all_match & (pred_idx == q_labels[..., j])
        return all_match

    # Continuous nearest-prototype accuracy over candidate targets in each episode
    dists = torch.cdist(preds, targets)
    best_j = dists.argmin(dim=-1)
    best_target = torch.gather(
        targets,
        dim=1,
        index=best_j.unsqueeze(-1).expand(-1, -1, targets.shape[-1]),
    )
    target_diff = torch.linalg.vector_norm(best_target - targets, dim=-1)
    exact_idx = best_j == torch.arange(num_queries, device=preds.device).unsqueeze(0)
    return exact_idx | (target_diff < 1e-5)


def _continuous_mi_bits_per_item(preds_2d: torch.Tensor, targets_2d: torch.Tensor) -> float:
    """Scale-invariant linearly recoverable mutual information per item (bits).

    Computes ``sum_d -0.5 * log2(max(1e-6, 1 - r_d^2))`` across value dimensions
    ``d`` where ``r_d = Corr(V_d, V_hat_d)``, with analytical finite-sample
    degrees-of-freedom debiasing ``d_active / (2 * (M - 2) * ln 2)`` so
    independent random noise yields ~0 bits instead of spurious sample inflation.
    """
    num_samples, value_dim = targets_2d.shape
    if num_samples < 3:
        return 0.0

    t_centered = targets_2d - targets_2d.mean(dim=0, keepdim=True)
    p_centered = preds_2d - preds_2d.mean(dim=0, keepdim=True)
    t_ss = t_centered.pow(2).sum(dim=0)
    p_ss = p_centered.pow(2).sum(dim=0)
    denom = torch.sqrt(t_ss * p_ss)

    valid = denom > 1e-12
    if not valid.any():
        return 0.0

    cov = (t_centered * p_centered).sum(dim=0)
    r = torch.where(valid, cov / denom.clamp(min=1e-12), torch.zeros_like(cov))
    r2 = r.pow(2).clamp(0.0, 1.0)
    raw_mi = float((-0.5 * torch.log2(torch.clamp(1.0 - r2, min=1e-6)))[valid].sum().item())

    # Finite-sample Miller-Madow / Gaussian degrees-of-freedom bias correction
    num_active = int(valid.sum().item())
    dof_bias = float(num_active) / (2.0 * float(max(num_samples - 2, 1)) * _LN2)
    return max(0.0, raw_mi - dof_bias)


def _discrete_pam_mi_bits_per_item(
    preds: torch.Tensor,
    episode: Episode,
    mask: torch.Tensor | None = None,
) -> float:
    """Exact per-coordinate Fano MI lower bound for multi-byte PAM codewords."""
    pam_tables = episode.metadata.extra["pam_tables"]
    bits_per_dim = episode.metadata.extra["quantization_bits_per_dim"]
    q_labels = episode.metadata.extra["query_coord_labels"].to(device=preds.device)

    total_bits = 0.0
    for j, (bj, table) in enumerate(zip(bits_per_dim, pam_tables)):
        if bj <= 0:
            continue
        tbl = table.to(device=preds.device, dtype=preds.dtype)
        pred_idx = (preds[..., j].unsqueeze(-1) - tbl.view(1, 1, -1)).abs().argmin(dim=-1)
        match = pred_idx == q_labels[..., j]
        if mask is not None:
            acc_j = float(match[mask].to(torch.float32).mean().item())
        else:
            acc_j = float(match.to(torch.float32).mean().item())
        c_j = 1 << bj
        p_err = max(0.0, min(1.0, 1.0 - acc_j))
        h_err = _binary_entropy(p_err) + p_err * math.log2(c_j - 1)
        total_bits += max(0.0, float(bj) - h_err)
    return total_bits


def _masked_mi_bits(
    preds: torch.Tensor,
    targets: torch.Tensor,
    correct_mat: torch.Tensor,
    episode: Episode,
    mask: torch.Tensor,
    bits_per_item_cap: float,
) -> float:
    """Compute recoverable MI bits on a boolean query subset mask (B, T_q)."""
    batch_size = int(targets.shape[0])
    n_items_per_batch = float(mask.sum().item()) / float(max(batch_size, 1))
    if n_items_per_batch <= 0.0:
        return 0.0

    if (
        episode.metadata.is_discrete
        and episode.metadata.num_classes is not None
        and episode.metadata.num_classes >= 2
    ):
        num_classes = int(episode.metadata.num_classes)
        acc_m = float(correct_mat[mask].to(torch.float32).mean().item())
        p_err = max(0.0, min(1.0, 1.0 - acc_m))
        h_err = _binary_entropy(p_err) + p_err * math.log2(num_classes - 1)
        bits_per_item = max(0.0, math.log2(num_classes) - h_err)
        return n_items_per_batch * min(bits_per_item, bits_per_item_cap)

    if episode.metadata.is_discrete and "pam_tables" in episode.metadata.extra:
        bits_per_item = _discrete_pam_mi_bits_per_item(preds, episode, mask=mask)
        return n_items_per_batch * min(bits_per_item, bits_per_item_cap)

    bits_per_item = _continuous_mi_bits_per_item(preds[mask], targets[mask])
    return n_items_per_batch * min(bits_per_item, bits_per_item_cap)


def evaluate_episode(
    predictions: torch.Tensor,
    episode: Episode,
    cost: MemoryCost,
) -> Dict[str, float]:
    """Evaluate predictions on an episode with information-theoretic & cost metrics.

    Computes:
      - Error & similarity: ``mse``, ``l2_error``, ``nmse``, ``cosine_sim``, ``recall_acc``
      - Information theory:
          - ``recoverable_bits_rd``: uncalibrated rate-distortion lower bound
            ``N_eff * sum_d 0.5 * log2(max(1, Var(V_d)/(MSE_d + eps)))`` (or exact
            discrete Fano bound for discrete tasks), capped at ``source_entropy_bits``
          - ``recoverable_bits_mi``: scale-invariant linearly recoverable mutual
            information ``N_eff * sum_d -0.5 * log2(max(1e-6, 1 - r_d^2))`` (with
            finite-sample dof debiasing; exact discrete Fano bound for discrete tasks),
            capped at ``source_entropy_bits``
          - ``recoverable_bits`` (= ``recoverable_bits_mi``), ``source_entropy_bits``,
            ``info_retention_ratio``, ``eta_memory``, ``eta_memory_rd``, ``eta_memory_mi``,
            ``shannon_budget_ratio``
      - Information Bottleneck proxies (whenever both seen and unseen/future masks exist):
          - ``ib_history_bits`` (seen training items), ``ib_predictive_bits`` (unseen items),
            ``ib_compression_ratio`` (``ib_predictive_bits / max(ib_history_bits, 1e-6)``)
      - Rule-shift stale retention metrics (when ``old_rule_targets`` is in ``metadata.extra``):
          - ``stale_rule_mse``, ``stale_rule_cosine``, ``rule_adaptation_ratio``
      - Resource accounting: ``state_bits``, ``state_bytes``, ``write_flops``,
        ``read_flops``, ``total_flops``
      - Per-mask sub-metrics for every non-empty boolean mask in ``episode.query_masks``:
        ``{mask}_mse``, ``{mask}_l2``, ``{mask}_cosine``, ``{mask}_acc``
    """
    with torch.no_grad():
        targets = episode.query_targets.detach().to(dtype=torch.float32)
        preds = predictions.detach().to(device=targets.device, dtype=torch.float32)

        if preds.shape != targets.shape:
            raise ValueError(
                f"Prediction shape {tuple(preds.shape)} does not match "
                f"query_targets shape {tuple(targets.shape)}"
            )

        diff = preds - targets
        sq_err = diff.pow(2)
        mse = float(sq_err.mean().item())
        l2_per_query = torch.linalg.vector_norm(diff, dim=-1)
        l2_error = float(l2_per_query.mean().item())

        var_per_dim = targets.var(dim=(0, 1), unbiased=False)
        target_var = float(var_per_dim.mean().item())
        nmse = float(mse / max(target_var, _EPS))

        cos_per_query = F.cosine_similarity(preds, targets, dim=-1, eps=_EPS)
        cosine_sim = float(cos_per_query.mean().item())

        correct_mat = _compute_per_query_correct(preds, targets, episode)
        recall_acc = float(correct_mat.to(torch.float32).mean().item())

        source_entropy_bits = float(episode.metadata.source_entropy_bits)
        num_queries = int(targets.shape[1])

        if "effective_items" in episode.metadata.extra:
            n_eff = float(episode.metadata.extra["effective_items"])
        elif (
            episode.metadata.is_discrete
            and episode.metadata.num_classes
            and episode.metadata.num_classes >= 2
        ):
            n_eff = min(float(num_queries), source_entropy_bits / math.log2(episode.metadata.num_classes))
        else:
            n_eff = float(num_queries)

        if (
            episode.metadata.is_discrete
            and episode.metadata.num_classes is not None
            and episode.metadata.num_classes >= 2
        ):
            num_classes = int(episode.metadata.num_classes)
            p_err = max(0.0, min(1.0, 1.0 - recall_acc))
            h_err = _binary_entropy(p_err) + p_err * math.log2(num_classes - 1)
            bits_per_item = max(0.0, math.log2(num_classes) - h_err)
            raw_rd = n_eff * bits_per_item
            raw_mi = raw_rd
        elif episode.metadata.is_discrete and "pam_tables" in episode.metadata.extra:
            bits_per_item = _discrete_pam_mi_bits_per_item(preds, episode, mask=None)
            raw_rd = n_eff * bits_per_item
            raw_mi = raw_rd
        else:
            mse_per_dim = sq_err.mean(dim=(0, 1))
            snr_ratio = torch.clamp(var_per_dim / (mse_per_dim + _EPS), min=1.0)
            mi_per_dim_rd = 0.5 * torch.log2(snr_ratio)
            raw_rd = n_eff * float(mi_per_dim_rd.sum().item())

            preds_2d = preds.reshape(-1, preds.shape[-1])
            targets_2d = targets.reshape(-1, targets.shape[-1])
            raw_mi = n_eff * _continuous_mi_bits_per_item(preds_2d, targets_2d)

        recoverable_bits_rd = float(min(source_entropy_bits, max(0.0, raw_rd)))
        recoverable_bits_mi = float(min(source_entropy_bits, max(0.0, raw_mi)))
        recoverable_bits = recoverable_bits_mi

        info_retention_ratio = float(recoverable_bits / max(source_entropy_bits, 1e-9))
        denom_state_bits = max(float(cost.state_bits), 1.0)
        eta_memory_rd = float(recoverable_bits_rd / denom_state_bits)
        eta_memory_mi = float(recoverable_bits_mi / denom_state_bits)
        eta_memory = eta_memory_mi
        shannon_budget_ratio = float(cost.state_bits) / max(source_entropy_bits, 1e-9)

        metrics: Dict[str, float] = {
            "mse": mse,
            "l2_error": l2_error,
            "nmse": nmse,
            "cosine_sim": cosine_sim,
            "recall_acc": recall_acc,
            "recoverable_bits": recoverable_bits,
            "recoverable_bits_rd": recoverable_bits_rd,
            "recoverable_bits_mi": recoverable_bits_mi,
            "source_entropy_bits": source_entropy_bits,
            "info_retention_ratio": info_retention_ratio,
            "eta_memory": eta_memory,
            "eta_memory_rd": eta_memory_rd,
            "eta_memory_mi": eta_memory_mi,
            "shannon_budget_ratio": shannon_budget_ratio,
            "state_bits": float(cost.state_bits),
            "state_bytes": float(cost.state_bytes),
            "write_flops": float(cost.write_flops),
            "read_flops": float(cost.read_flops),
            "total_flops": float(cost.total_flops),
        }

        mse_per_query = sq_err.mean(dim=-1)
        seen_union: torch.Tensor | None = None
        unseen_union: torch.Tensor | None = None

        for mask_name, raw_mask in episode.query_masks.items():
            mask = raw_mask.to(device=targets.device, dtype=torch.bool)
            if mask.any():
                metrics[f"{mask_name}_mse"] = float(mse_per_query[mask].mean().item())
                metrics[f"{mask_name}_l2"] = float(l2_per_query[mask].mean().item())
                metrics[f"{mask_name}_cosine"] = float(cos_per_query[mask].mean().item())
                metrics[f"{mask_name}_acc"] = float(correct_mat[mask].to(torch.float32).mean().item())

            if mask_name == "seen" or mask_name.startswith("seen_"):
                seen_union = mask if seen_union is None else (seen_union | mask)
            elif (
                mask_name == "unseen"
                or mask_name.startswith("unseen_")
                or mask_name.startswith("future_")
                or mask_name.startswith("new_rule_")
            ):
                unseen_union = mask if unseen_union is None else (unseen_union | mask)

        # Information Bottleneck proxies I(H; M) and I(M; Y)
        if seen_union is not None and unseen_union is not None and seen_union.any() and unseen_union.any():
            bits_per_item_cap = source_entropy_bits / max(n_eff, 1.0)
            ib_history_bits = _masked_mi_bits(
                preds, targets, correct_mat, episode, seen_union, bits_per_item_cap
            )
            ib_predictive_bits = _masked_mi_bits(
                preds, targets, correct_mat, episode, unseen_union, bits_per_item_cap
            )
            metrics["ib_history_bits"] = float(ib_history_bits)
            metrics["ib_predictive_bits"] = float(ib_predictive_bits)
            metrics["ib_compression_ratio"] = float(ib_predictive_bits / max(ib_history_bits, 1e-6))

        # Rule-shift stale retention vs. adaptation diagnostics (M8)
        old_targets_raw = episode.metadata.extra.get("old_rule_targets")
        if isinstance(old_targets_raw, torch.Tensor):
            old_targets = old_targets_raw.to(device=targets.device, dtype=torch.float32)
            eval_mask = unseen_union if (unseen_union is not None and unseen_union.any()) else torch.ones(
                targets.shape[:2], device=targets.device, dtype=torch.bool
            )
            stale_mse = float((preds - old_targets).pow(2).mean(dim=-1)[eval_mask].mean().item())
            stale_cos = float(
                F.cosine_similarity(preds, old_targets, dim=-1, eps=_EPS)[eval_mask].mean().item()
            )
            new_mse = float(mse_per_query[eval_mask].mean().item())
            metrics["stale_rule_mse"] = stale_mse
            metrics["stale_rule_cosine"] = stale_cos
            metrics["rule_adaptation_ratio"] = float(stale_mse / max(new_mse, _EPS))

        return metrics


def gaussian_rate_distortion(
    variance: float,
    dim: int,
    distortions: List[float],
) -> List[Dict[str, float]]:
    """Theoretical Gaussian Rate-Distortion curve R(D) = (d/2) * max(0, log2(sigma^2 / D))."""
    var = float(variance)
    d_int = int(dim)
    curve: List[Dict[str, float]] = []
    for dist in distortions:
        d_val = float(dist)
        if var <= 0.0:
            rate = 0.0
        else:
            ratio = var / max(d_val, 1e-12)
            rate = 0.5 * d_int * max(0.0, math.log2(max(ratio, 1e-12)))
        curve.append(
            {
                "distortion": d_val,
                "rate_bits": float(rate),
                "rate_bits_per_dim": float(rate / max(d_int, 1)),
            }
        )
    return curve


def compute_pareto_frontier(
    points: List[Dict[str, Any]],
    x_key: str = "state_bytes",
    y_key: str = "recoverable_bits",
    minimize_x: bool = True,
    maximize_y: bool = True,
) -> List[Dict[str, Any]]:
    """Return non-dominated Pareto-optimal points sorted along ``x_key``."""
    valid: List[Dict[str, Any]] = []
    for pt in points:
        if x_key in pt and y_key in pt:
            xv = float(pt[x_key])
            yv = float(pt[y_key])
            if math.isfinite(xv) and math.isfinite(yv):
                valid.append(pt)

    def _obj(pt: Dict[str, Any]) -> tuple[float, float]:
        xv = float(pt[x_key])
        yv = float(pt[y_key])
        return (xv if minimize_x else -xv, -yv if maximize_y else yv)

    frontier: List[Dict[str, Any]] = []
    objs = [_obj(p) for p in valid]
    for i, (xi, yi) in enumerate(objs):
        dominated = False
        for j, (xj, yj) in enumerate(objs):
            if i == j:
                continue
            if xj <= xi and yj <= yi and (xj < xi or yj < yi):
                dominated = True
                break
        if not dominated:
            frontier.append(valid[i])

    frontier.sort(key=lambda p: (float(p[x_key]), float(p[y_key])), reverse=not minimize_x)
    return frontier
