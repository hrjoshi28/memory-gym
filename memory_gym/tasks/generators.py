"""Deterministic procedural task generators for MemoryGym (M1-M8).

Every generator takes an explicit ``seed`` and constructs a local
``torch.Generator`` so repeated calls are 100% reproducible without mutating
PyTorch's global RNG state.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from memory_gym.core import Episode, TaskMetadata

_EPS = 1e-8


def _make_generator(seed: int) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


def _normalize(x: torch.Tensor, dim: int = -1, eps: float = _EPS) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp(min=eps)


def _sample_unit_keys(
    batch_size: int,
    num_keys: int,
    key_dim: int,
    key_correlation: float,
    orthogonal_keys: bool,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample unit-norm keys of shape (B, N, d_k) with optional correlation or orthogonality."""
    rho = float(key_correlation)
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"key_correlation must be in [0, 1], got {rho}")

    if rho > 0.0:
        c = _normalize(torch.randn((batch_size, 1, key_dim), generator=gen))
        u = torch.randn((batch_size, num_keys, key_dim), generator=gen)
        if key_dim >= 2:
            proj = (u * c).sum(dim=-1, keepdim=True) * c
            u = u - proj
        u = _normalize(u)
        keys = math.sqrt(rho) * c + math.sqrt(1.0 - rho) * u
        return _normalize(keys)

    if orthogonal_keys and num_keys <= key_dim:
        mats = []
        for _ in range(batch_size):
            a = torch.randn((key_dim, key_dim), generator=gen)
            q, r = torch.linalg.qr(a)
            diag_sign = torch.sign(torch.diag(r))
            diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
            q = q * diag_sign.unsqueeze(0)
            mats.append(q[:num_keys, :])
        return _normalize(torch.stack(mats, dim=0))

    return _normalize(torch.randn((batch_size, num_keys, key_dim), generator=gen))


def _haar_orthogonal(dim: int, gen: torch.Generator) -> torch.Tensor:
    """Sample a Haar-uniform orthogonal matrix in O(dim)."""
    a = torch.randn((dim, dim), generator=gen)
    q, r = torch.linalg.qr(a)
    diag_sign = torch.sign(torch.diag(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    return q * diag_sign.unsqueeze(0)


def _sample_class_prototypes(
    num_classes: int,
    value_dim: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Create deterministic well-separated unit-norm class prototypes (C, d_v)."""
    if num_classes <= value_dim:
        q = _haar_orthogonal(value_dim, gen)
        return _normalize(q[:num_classes, :])
    return _normalize(torch.randn((num_classes, value_dim), generator=gen))


def _make_raw_tokens(
    write_keys: torch.Tensor,
    write_values: torch.Tensor,
    query_keys: torch.Tensor,
    query_targets: torch.Tensor,
    include_timestamps: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build Track-2 raw observation tokens with zero target leakage on queries.

    When ``include_timestamps=True``, appends normalized write time ``t / T``
    to ``raw_write_tokens`` and ``1.0`` to ``raw_query_tokens``.
    """
    raw_write = torch.cat([write_keys, write_values], dim=-1)
    raw_query = torch.cat([query_keys, torch.zeros_like(query_targets)], dim=-1)
    if include_timestamps:
        batch_size, num_writes, _ = write_keys.shape
        num_queries = query_keys.shape[1]
        t_write = (
            torch.arange(num_writes, dtype=write_keys.dtype) / float(max(num_writes, 1))
        ).view(1, num_writes, 1).expand(batch_size, -1, 1)
        t_query = torch.ones((batch_size, num_queries, 1), dtype=query_keys.dtype)
        raw_write = torch.cat([raw_write, t_write], dim=-1)
        raw_query = torch.cat([raw_query, t_query], dim=-1)
    return raw_write, raw_query


def _batch_shuffle_indices(
    batch_size: int,
    length: int,
    gen: torch.Generator,
) -> torch.Tensor:
    return torch.stack([torch.randperm(length, generator=gen) for _ in range(batch_size)], dim=0)


def _gather_seq(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather along dim=1 for (B, T, D) or (B, T) tensors using (B, T_out) indices."""
    if x.ndim == 2:
        return torch.gather(x, dim=1, index=idx)
    expand_idx = idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, dim=1, index=expand_idx)


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _pam_levels(num_bits: int, target_var: float) -> torch.Tensor:
    """Return ``2**num_bits`` equally spaced zero-mean PAM levels with exact variance ``target_var``."""
    num_levels = 1 << num_bits
    levels = torch.arange(num_levels, dtype=torch.float32) - 0.5 * (num_levels - 1)
    var = float(levels.pow(2).mean().item())
    if var > 0.0:
        levels = levels * math.sqrt(target_var / var)
    return levels


def generate_m1_associative(
    batch_size: int = 8,
    num_pairs: int = 16,
    key_dim: int = 16,
    value_dim: int = 16,
    key_correlation: float = 0.0,
    value_bits: int = 8,
    discrete: bool = False,
    num_classes: int = 16,
    orthogonal_keys: bool = False,
    seed: int = 0,
) -> Episode:
    """M1 Associative Memory / MQAR episode generator.

    Writes ``num_pairs`` key-value associations and queries all of them in a
    deterministically shuffled order.

    - Keys are unit-normalized; when ``key_correlation > 0``, pairwise expected
      cosine similarity is approximately ``key_correlation``.
    - If ``discrete=True``, targets are drawn uniformly from ``num_classes``
      unit-norm class prototypes with exact entropy ``N * log2(num_classes)``.
    - If ``discrete=False``, targets are isotropic Gaussian vectors
      ``v ~ N(0, I / d_v)`` (expected unit norm) with analytical rate-distortion
      bit budget ``source_entropy_bits = num_pairs * value_bits``.
    """
    gen = _make_generator(seed)
    write_keys = _sample_unit_keys(
        batch_size=batch_size,
        num_keys=num_pairs,
        key_dim=key_dim,
        key_correlation=key_correlation,
        orthogonal_keys=orthogonal_keys,
        gen=gen,
    )

    extra: Dict[str, object] = {
        "key_correlation": float(key_correlation),
        "value_bits": int(value_bits),
        "orthogonal_keys": bool(orthogonal_keys),
        "effective_items": float(num_pairs),
        "source_is_exact_entropy": bool(discrete),
    }

    query_labels = None
    if discrete:
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2 for discrete M1, got {num_classes}")
        prototypes = _sample_class_prototypes(num_classes, value_dim, gen)
        labels = torch.randint(0, num_classes, (batch_size, num_pairs), generator=gen, dtype=torch.long)
        write_values = prototypes[labels]
        source_entropy_bits = float(num_pairs * math.log2(num_classes))
        extra["class_prototypes"] = prototypes
        extra["entropy_formula"] = "N * log2(num_classes)"
    else:
        write_values = torch.randn((batch_size, num_pairs, value_dim), generator=gen) / math.sqrt(value_dim)
        labels = None
        source_entropy_bits = float(num_pairs * value_bits)
        extra["entropy_formula"] = "N * value_bits (Gaussian rate-distortion budget)"

    perm = _batch_shuffle_indices(batch_size, num_pairs, gen)
    query_keys = _gather_seq(write_keys, perm)
    query_targets = _gather_seq(write_values, perm)
    if labels is not None:
        query_labels = _gather_seq(labels, perm)

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, query_keys, query_targets)
    metadata = TaskMetadata(
        task_id="M1_associative",
        ability="M1",
        num_writes=num_pairs,
        num_queries=num_pairs,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=bool(discrete),
        num_classes=int(num_classes) if discrete else None,
        extra=extra,
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=query_labels,
        query_masks={},
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def generate_m1_shannon_cliff(
    batch_size: int = 8,
    num_pairs: int = 32,
    key_dim: int = 16,
    value_dim: int = 16,
    value_bits: int = 8,
    orthogonal_keys: bool = False,
    seed: int = 0,
) -> Episode:
    """True Shannon Cliff exact discrete quantized associative recall generator.

    Maps ``num_pairs`` unit-norm keys to exact uniform ``value_bits``-bit
    discrete codewords so ``H(V | K) = num_pairs * value_bits`` is 100% exact
    with zero arbitrary continuous caps:

    - For ``1 <= value_bits <= 8``: explicit codebook of ``C = 2**value_bits``
      maximally separated codewords (unit-norm rotated hypercube vertices when
      ``value_bits <= value_dim``, or exact multi-bit PAM product codebook when
      ``value_bits > value_dim``), with ``is_discrete=True`` and ``query_labels``.
    - For ``value_bits > 8``: exact coordinate-wise multi-bit PAM codewords with
      ``sum_j b_j = value_bits`` bits distributed across ``value_dim`` coordinates
      (each coordinate uniform over ``2**b_j`` symmetric levels), storing exact
      per-coordinate bit allocations in ``metadata.extra["quantization_bits_per_dim"]``
      for exact discrete symbol decoding.
    """
    if value_bits < 1:
        raise ValueError(f"value_bits must be >= 1, got {value_bits}")
    if num_pairs < 1:
        raise ValueError(f"num_pairs must be >= 1, got {num_pairs}")

    gen = _make_generator(seed)
    write_keys = _sample_unit_keys(
        batch_size=batch_size,
        num_keys=num_pairs,
        key_dim=key_dim,
        key_correlation=0.0,
        orthogonal_keys=orthogonal_keys,
        gen=gen,
    )

    source_entropy_bits = float(num_pairs * value_bits)
    extra: Dict[str, object] = {
        "value_bits": int(value_bits),
        "orthogonal_keys": bool(orthogonal_keys),
        "effective_items": float(num_pairs),
        "source_is_exact_entropy": True,
        "entropy_formula": "N * value_bits (exact discrete uniform codewords)",
    }

    if value_bits <= 8:
        num_classes = 1 << value_bits
        if value_bits <= value_dim:
            # All 2^b vertices of {-1, +1}^b / sqrt(b), zero-padded to d_v and Haar-rotated
            ints = torch.arange(num_classes, dtype=torch.long)
            bits = ((ints.unsqueeze(1) >> torch.arange(value_bits, dtype=torch.long)) & 1).to(torch.float32)
            verts = (2.0 * bits - 1.0) / math.sqrt(float(value_bits))
            if value_dim > value_bits:
                pad = torch.zeros((num_classes, value_dim - value_bits), dtype=torch.float32)
                verts = torch.cat([verts, pad], dim=-1)
            rot = _haar_orthogonal(value_dim, gen)
            prototypes = _normalize(verts @ rot, dim=-1)
        else:
            # Exact product PAM codebook of size 2^value_bits in R^{value_dim}
            base_b, rem_b = divmod(value_bits, value_dim)
            bits_per_dim = [base_b + (1 if j < rem_b else 0) for j in range(value_dim)]
            pam_tables = [_pam_levels(bj, 1.0 / float(value_dim)) for bj in bits_per_dim]
            ints = torch.arange(num_classes, dtype=torch.long)
            cols = []
            shift = 0
            for bj, table in zip(bits_per_dim, pam_tables):
                mask = (1 << bj) - 1
                coord_idx = (ints >> shift) & mask
                cols.append(table[coord_idx])
                shift += bj
            prototypes = torch.stack(cols, dim=-1)

        labels = torch.randint(0, num_classes, (batch_size, num_pairs), generator=gen, dtype=torch.long)
        write_values = prototypes[labels]
        extra["class_prototypes"] = prototypes

        perm = _batch_shuffle_indices(batch_size, num_pairs, gen)
        query_keys = _gather_seq(write_keys, perm)
        query_targets = _gather_seq(write_values, perm)
        query_labels = _gather_seq(labels, perm)
        is_discrete = True
        meta_num_classes: int | None = num_classes
    else:
        # Multi-byte exact coordinate-wise PAM codewords (exact entropy = N * value_bits)
        base_b, rem_b = divmod(value_bits, value_dim)
        bits_per_dim = [base_b + (1 if j < rem_b else 0) for j in range(value_dim)]
        coord_tensors = []
        coord_labels = []
        pam_tables: List[torch.Tensor] = []
        for bj in bits_per_dim:
            if bj == 0:
                table = torch.zeros(1, dtype=torch.float32)
                idx = torch.zeros((batch_size, num_pairs), dtype=torch.long)
            else:
                table = _pam_levels(bj, 1.0 / float(value_dim))
                idx = torch.randint(0, 1 << bj, (batch_size, num_pairs), generator=gen, dtype=torch.long)
            pam_tables.append(table)
            coord_labels.append(idx)
            coord_tensors.append(table[idx])
        write_values = torch.stack(coord_tensors, dim=-1)  # (B, N, d_v)
        coord_label_mat = torch.stack(coord_labels, dim=-1)  # (B, N, d_v)

        perm = _batch_shuffle_indices(batch_size, num_pairs, gen)
        query_keys = _gather_seq(write_keys, perm)
        query_targets = _gather_seq(write_values, perm)
        query_coord_labels = _gather_seq(coord_label_mat, perm)
        query_labels = None
        is_discrete = True
        meta_num_classes = None
        extra["quantization_bits_per_dim"] = bits_per_dim
        extra["pam_tables"] = pam_tables
        extra["query_coord_labels"] = query_coord_labels

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, query_keys, query_targets)
    metadata = TaskMetadata(
        task_id="M1_shannon_cliff",
        ability="M1",
        num_writes=num_pairs,
        num_queries=num_pairs,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=is_discrete,
        num_classes=meta_num_classes,
        extra=extra,
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=query_labels,
        query_masks={},
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def generate_m2_pattern_completion(
    batch_size: int = 8,
    num_patterns: int = 12,
    dim: int = 16,
    corruption_prob: float = 0.3,
    noise_std: float = 0.15,
    seed: int = 0,
) -> Episode:
    """M2 Auto-Associative Pattern Completion episode generator.

    Stores clean unit-norm patterns ``(x_i, x_i)`` and queries with randomly
    masked (``corruption_prob``) and Gaussian-noised (``noise_std``) cues,
    evaluating clean reconstruction of ``x_i``.
    """
    gen = _make_generator(seed)
    patterns = _normalize(torch.randn((batch_size, num_patterns, dim), generator=gen))
    write_keys = patterns
    write_values = patterns.clone()

    perm = _batch_shuffle_indices(batch_size, num_patterns, gen)
    query_targets = _gather_seq(patterns, perm)

    keep_mask = (torch.rand((batch_size, num_patterns, dim), generator=gen) >= float(corruption_prob)).to(
        patterns.dtype
    )
    noise = float(noise_std) * torch.randn((batch_size, num_patterns, dim), generator=gen)
    corrupted = query_targets * keep_mask + noise
    query_keys = _normalize(corrupted)

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, query_keys, query_targets)
    source_entropy_bits = float(num_patterns * 8.0)
    metadata = TaskMetadata(
        task_id="M2_pattern_completion",
        ability="M2",
        num_writes=num_patterns,
        num_queries=num_patterns,
        key_dim=dim,
        value_dim=dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=False,
        num_classes=None,
        extra={
            "corruption_prob": float(corruption_prob),
            "noise_std": float(noise_std),
            "effective_items": float(num_patterns),
            "source_is_exact_entropy": False,
        },
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=None,
        query_masks={},
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def _autoregressive_context_keys(
    symbols: torch.Tensor,
    vocab_size: int,
    key_dim: int,
    context_window: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Build generic regime-agnostic autoregressive context-window keys (B, L, d_k).

    For each position ``t``, encodes the preceding ``w = context_window`` symbols
    ``(s_{t-1}, ..., s_{t-w})`` (with a dedicated ``<BOS>`` token for ``t - j < 0``)
    using lag-specific deterministic unit-norm symbol embeddings with gentle
    recency weighting, normalized to unit norm. Contains zero regime or period
    priors.
    """
    batch_size, total_len = symbols.shape
    w = max(1, int(context_window))
    bos_id = vocab_size

    # Lag-specific orthogonal/Gaussian symbol embedding tables: (w, vocab_size + 1, d_k)
    lag_tables = []
    for _ in range(w):
        lag_tables.append(_sample_class_prototypes(vocab_size + 1, key_dim, gen))

    # Build padded history buffer so lag j looks up index (t + w - j)
    bos_pad = torch.full((batch_size, w), bos_id, dtype=torch.long)
    padded = torch.cat([bos_pad, symbols], dim=1)  # (B, w + L)

    keys = torch.zeros((batch_size, total_len, key_dim), dtype=torch.float32)
    for j in range(1, w + 1):
        weight = 0.75 ** (j - 1)
        lag_syms = padded[:, w - j : w - j + total_len]  # (B, L)
        keys = keys + weight * lag_tables[j - 1][lag_syms]

    return _normalize(keys, dim=-1)


def generate_m3_compression(
    batch_size: int = 8,
    seq_len: int = 32,
    key_dim: int = 16,
    value_dim: int = 16,
    regime: str = "periodic",
    vocab_size: int = 8,
    period: int = 4,
    markov_stay_prob: float = 0.85,
    include_future_extrap: bool = False,
    extrap_steps: int = 8,
    context_window: int = 4,
    seed: int = 0,
) -> Episode:
    """M3 Controlled Information Compression across 4 exact-entropy regimes.

    Uses generic autoregressive context-window keys (previous ``context_window``
    symbols, completely agnostic to regime or period) so memory operators must
    genuinely discover periodic, Markov, or hierarchical regularity rather than
    relying on hand-crafted period harmonics.

    Regimes:
      - ``"periodic"``: random cycle of length ``period`` tiled across the stream.
        Exact entropy of the written prefix: ``min(period, seq_len) * log2(V)``.
      - ``"markov"``: 1st-order Markov chain with self-transition ``markov_stay_prob``
        and uniform transitions to the other ``V - 1`` states.
        Exact entropy: ``log2(V) + (L - 1) * (h2(p) + (1 - p) * log2(V - 1))``.
      - ``"hierarchical"``: 2-level grammar with 4 distinct length-4 motifs.
        Exact entropy: ``ceil(L / 4) * log2(min(4, V))``.
      - ``"uniform_random"``: i.i.d. uniform over ``V``.
        Exact entropy: ``L * log2(V)``.

    When ``include_future_extrap=True``, appends ``extrap_steps`` unseen future
    positions to the query set (never written to memory) and populates
    ``query_masks={"seen": ..., "future_extrap": ...}``.
    """
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if include_future_extrap and extrap_steps < 1:
        raise ValueError(f"extrap_steps must be >= 1 when include_future_extrap=True, got {extrap_steps}")

    gen = _make_generator(seed)
    prototypes = _sample_class_prototypes(vocab_size, value_dim, gen)
    n_extrap = int(extrap_steps) if include_future_extrap else 0
    total_len = seq_len + n_extrap

    if regime == "periodic":
        eff_period = min(max(1, int(period)), seq_len)
        base = torch.randint(0, vocab_size, (batch_size, eff_period), generator=gen, dtype=torch.long)
        reps = (total_len + eff_period - 1) // eff_period
        symbols_full = base.repeat(1, reps)[:, :total_len]
        source_entropy_bits = float(eff_period * math.log2(vocab_size))
        entropy_formula = f"{eff_period} * log2({vocab_size})"

    elif regime == "markov":
        p = float(markov_stay_prob)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"markov_stay_prob must be in [0, 1], got {p}")
        symbols_full = torch.empty((batch_size, total_len), dtype=torch.long)
        symbols_full[:, 0] = torch.randint(0, vocab_size, (batch_size,), generator=gen, dtype=torch.long)
        for t in range(1, total_len):
            stay = torch.rand((batch_size,), generator=gen) < p
            offset = torch.randint(1, vocab_size, (batch_size,), generator=gen, dtype=torch.long)
            switched = (symbols_full[:, t - 1] + offset) % vocab_size
            symbols_full[:, t] = torch.where(stay, symbols_full[:, t - 1], switched)
        h_rate = _binary_entropy(p) + (1.0 - p) * math.log2(vocab_size - 1)
        source_entropy_bits = float(math.log2(vocab_size) + (seq_len - 1) * h_rate)
        entropy_formula = "log2(V) + (L - 1) * (h2(p) + (1 - p) * log2(V - 1))"

    elif regime == "hierarchical":
        chunk_len = 4
        num_motifs = min(4, vocab_size)
        motifs = torch.tensor(
            [[(m + j * (m + 1)) % vocab_size for j in range(chunk_len)] for m in range(num_motifs)],
            dtype=torch.long,
        )
        num_chunks_total = (total_len + chunk_len - 1) // chunk_len
        num_chunks_seen = (seq_len + chunk_len - 1) // chunk_len
        motif_choices = torch.randint(
            0, num_motifs, (batch_size, num_chunks_total), generator=gen, dtype=torch.long
        )
        symbols_full = motifs[motif_choices].reshape(batch_size, num_chunks_total * chunk_len)[:, :total_len]
        source_entropy_bits = float(num_chunks_seen * math.log2(num_motifs))
        entropy_formula = f"ceil(L / 4) * log2({num_motifs})"

    elif regime == "uniform_random":
        symbols_full = torch.randint(0, vocab_size, (batch_size, total_len), generator=gen, dtype=torch.long)
        source_entropy_bits = float(seq_len * math.log2(vocab_size))
        entropy_formula = "L * log2(V)"

    else:
        raise ValueError(
            f"Unknown M3 regime {regime!r}; expected one of "
            "'periodic', 'markov', 'hierarchical', 'uniform_random'"
        )

    keys_full = _autoregressive_context_keys(
        symbols=symbols_full,
        vocab_size=vocab_size,
        key_dim=key_dim,
        context_window=context_window,
        gen=gen,
    )
    values_full = prototypes[symbols_full]

    write_keys = keys_full[:, :seq_len, :].clone()
    write_values = values_full[:, :seq_len, :].clone()

    query_keys = keys_full.clone()
    query_targets = values_full.clone()
    query_labels = symbols_full.clone()

    query_masks: Dict[str, torch.Tensor] = {}
    if include_future_extrap:
        seen_mask = torch.zeros((batch_size, total_len), dtype=torch.bool)
        future_mask = torch.zeros((batch_size, total_len), dtype=torch.bool)
        seen_mask[:, :seq_len] = True
        future_mask[:, seq_len:] = True
        query_masks = {
            "seen": seen_mask,
            "future_extrap": future_mask,
        }

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, query_keys, query_targets)
    effective_items = source_entropy_bits / max(math.log2(vocab_size), _EPS)

    metadata = TaskMetadata(
        task_id=f"M3_compression_{regime}",
        ability="M3",
        num_writes=seq_len,
        num_queries=total_len,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=True,
        num_classes=int(vocab_size),
        extra={
            "regime": regime,
            "vocab_size": int(vocab_size),
            "period": int(period),
            "markov_stay_prob": float(markov_stay_prob),
            "include_future_extrap": bool(include_future_extrap),
            "extrap_steps": int(n_extrap),
            "context_window": int(context_window),
            "entropy_formula": entropy_formula,
            "class_prototypes": prototypes,
            "effective_items": float(effective_items),
            "source_is_exact_entropy": True,
        },
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=query_labels,
        query_masks=query_masks,
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def generate_m4_latent_world(
    batch_size: int = 8,
    num_train: int = 24,
    num_test_id: int = 12,
    num_test_ood: int = 12,
    key_dim: int = 12,
    value_dim: int = 8,
    world: str = "linear",
    noise_std: float = 0.0,
    exception_frac: float = 0.0,
    seed: int = 0,
) -> Episode:
    """M4 Structural Abstraction / Latent-World Benchmark.

    Samples a fresh hidden generative rule per batch episode across 5 worlds:
      - ``"linear"``: ``y = W x + b + eps``
      - ``"polynomial"``: ``y = W_1 x + W_2 ((d_k * x^2 - 1) / sqrt(2)) + b + eps``
      - ``"periodic"``: ``y = A sin(omega * x + phi) + eps``
      - ``"low_rank"``: ``y = U V^T x + b + eps`` with rank ``min(3, d_k, d_v)``
      - ``"linear_with_exceptions"``: linear rule + ``round(num_train * exception_frac)``
        unpredictable arbitrary exception targets with large structural residual.

    Query masks: ``seen_structural``, ``seen_exception``, ``unseen_id``, ``unseen_ood``.
    """
    gen = _make_generator(seed)
    scale_x = 1.0 / math.sqrt(key_dim)

    x_train = torch.randn((batch_size, num_train, key_dim), generator=gen) * scale_x
    x_id = torch.randn((batch_size, num_test_id, key_dim), generator=gen) * scale_x
    ood_shift = torch.randn((batch_size, 1, key_dim), generator=gen) * (0.35 * scale_x)
    x_ood = torch.randn((batch_size, num_test_ood, key_dim), generator=gen) * (1.8 * scale_x) + ood_shift

    x_all = torch.cat([x_train, x_id, x_ood], dim=1)

    if world in ("linear", "linear_with_exceptions"):
        w = torch.randn((batch_size, key_dim, value_dim), generator=gen) / math.sqrt(value_dim)
        b = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))
        y_clean = torch.bmm(x_all, w) + b
        struct_vecs = key_dim + 1

    elif world == "low_rank":
        rank = min(3, key_dim, value_dim)
        v_mat = torch.randn((batch_size, key_dim, rank), generator=gen)
        u_mat = torch.randn((batch_size, rank, value_dim), generator=gen) / math.sqrt(rank * value_dim)
        b = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))
        y_clean = torch.bmm(torch.bmm(x_all, v_mat), u_mat) + b
        struct_vecs = rank + 1

    elif world == "polynomial":
        w1 = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(0.5 / value_dim)
        w2 = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(0.5 / (key_dim * value_dim))
        b = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))
        quad_feat = (key_dim * (x_all ** 2) - 1.0) / math.sqrt(2.0)
        y_clean = torch.bmm(x_all, w1) + torch.bmm(quad_feat, w2) + b
        struct_vecs = 2 * key_dim + 1

    elif world == "periodic":
        omega = (1.5 + 2.0 * torch.rand((batch_size, 1, key_dim), generator=gen)) * math.sqrt(key_dim)
        phi = 2.0 * math.pi * torch.rand((batch_size, 1, key_dim), generator=gen)
        amp = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(2.0 / (key_dim * value_dim))
        y_clean = torch.bmm(torch.sin(omega * x_all + phi), amp)
        struct_vecs = 2 * key_dim + 1

    else:
        raise ValueError(
            f"Unknown M4 world {world!r}; expected one of "
            "'linear', 'polynomial', 'periodic', 'low_rank', 'linear_with_exceptions'"
        )

    y_train = y_clean[:, :num_train, :].clone()
    y_id = y_clean[:, num_train : num_train + num_test_id, :].clone()
    y_ood = y_clean[:, num_train + num_test_id :, :].clone()

    if noise_std > 0.0:
        y_train = y_train + float(noise_std) * torch.randn(y_train.shape, generator=gen) / math.sqrt(value_dim)

    num_exc = int(round(num_train * float(exception_frac)))
    num_exc = max(0, min(num_train, num_exc))
    exc_mask_train = torch.zeros((batch_size, num_train), dtype=torch.bool)
    if num_exc > 0:
        for b_idx in range(batch_size):
            exc_idx = torch.randperm(num_train, generator=gen)[:num_exc]
            exc_mask_train[b_idx, exc_idx] = True
            residual_dir = _normalize(torch.randn((num_exc, value_dim), generator=gen))
            y_train[b_idx, exc_idx] = y_train[b_idx, exc_idx] + 1.5 * residual_dir

    total_queries = num_train + num_test_id + num_test_ood
    query_keys = torch.cat([x_train, x_id, x_ood], dim=1)
    query_targets = torch.cat([y_train, y_id, y_ood], dim=1)

    seen_structural = torch.zeros((batch_size, total_queries), dtype=torch.bool)
    seen_exception = torch.zeros((batch_size, total_queries), dtype=torch.bool)
    unseen_id = torch.zeros((batch_size, total_queries), dtype=torch.bool)
    unseen_ood = torch.zeros((batch_size, total_queries), dtype=torch.bool)

    seen_structural[:, :num_train] = ~exc_mask_train
    seen_exception[:, :num_train] = exc_mask_train
    unseen_id[:, num_train : num_train + num_test_id] = True
    unseen_ood[:, num_train + num_test_id :] = True

    num_struct = num_train - num_exc
    effective_items = max(1, min(num_struct, struct_vecs) + num_exc)
    bits_per_effective_vec = float(max(8, 2 * value_dim))
    source_entropy_bits = float(effective_items * bits_per_effective_vec)

    raw_write, raw_query = _make_raw_tokens(x_train, y_train, query_keys, query_targets)
    metadata = TaskMetadata(
        task_id=f"M4_latent_world_{world}",
        ability="M4",
        num_writes=num_train,
        num_queries=total_queries,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=False,
        num_classes=None,
        extra={
            "world": world,
            "noise_std": float(noise_std),
            "exception_frac": float(exception_frac),
            "num_exceptions": int(num_exc),
            "effective_items": float(effective_items),
            "source_is_exact_entropy": False,
        },
    )
    return Episode(
        write_keys=x_train,
        write_values=y_train,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=None,
        query_masks={
            "seen_structural": seen_structural,
            "seen_exception": seen_exception,
            "unseen_id": unseen_id,
            "unseen_ood": unseen_ood,
        },
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def generate_m5_memory_editing(
    batch_size: int = 8,
    num_keys: int = 16,
    num_edits: int = 4,
    key_dim: int = 16,
    value_dim: int = 16,
    key_correlation: float = 0.0,
    include_timestamps: bool = False,
    seed: int = 0,
) -> Episode:
    """M5 Memory Editing / Rewriting episode generator.

    Writes ``num_keys`` initial KV pairs, then appends ``num_edits`` overwrites
    to a random subset of keys with orthogonal/independent new values. Queries
    all ``num_keys`` keys expecting the latest value.

    When ``include_timestamps=True``, appends normalized write time ``t / T`` to
    ``raw_write_tokens`` and ``1.0`` to ``raw_query_tokens`` for Track 2 controls
    separating position-blind from timestamped memory operators.

    Query masks: ``edited``, ``untouched``.
    """
    gen = _make_generator(seed)
    keys = _sample_unit_keys(
        batch_size=batch_size,
        num_keys=num_keys,
        key_dim=key_dim,
        key_correlation=key_correlation,
        orthogonal_keys=False,
        gen=gen,
    )
    v_init = torch.randn((batch_size, num_keys, value_dim), generator=gen) / math.sqrt(value_dim)

    eff_edits = max(0, min(int(num_edits), int(num_keys)))
    latest_values = v_init.clone()
    edited_flags = torch.zeros((batch_size, num_keys), dtype=torch.bool)

    if eff_edits > 0:
        edit_keys_list = []
        edit_vals_list = []
        for b_idx in range(batch_size):
            chosen = torch.randperm(num_keys, generator=gen)[:eff_edits]
            edited_flags[b_idx, chosen] = True
            k_edit = keys[b_idx, chosen]
            old_v = v_init[b_idx, chosen]
            new_v = torch.randn((eff_edits, value_dim), generator=gen) / math.sqrt(value_dim)
            if value_dim >= 2:
                old_dir = _normalize(old_v)
                new_v = new_v - (new_v * old_dir).sum(dim=-1, keepdim=True) * old_dir
                new_v = new_v * math.sqrt(float(value_dim) / float(value_dim - 1))
            latest_values[b_idx, chosen] = new_v
            edit_keys_list.append(k_edit)
            edit_vals_list.append(new_v)

        edit_keys = torch.stack(edit_keys_list, dim=0)
        edit_vals = torch.stack(edit_vals_list, dim=0)
        write_keys = torch.cat([keys, edit_keys], dim=1)
        write_values = torch.cat([v_init, edit_vals], dim=1)
    else:
        write_keys = keys
        write_values = v_init

    perm = _batch_shuffle_indices(batch_size, num_keys, gen)
    query_keys = _gather_seq(keys, perm)
    query_targets = _gather_seq(latest_values, perm)
    edited_mask = _gather_seq(edited_flags, perm)
    untouched_mask = ~edited_mask

    raw_write, raw_query = _make_raw_tokens(
        write_keys,
        write_values,
        query_keys,
        query_targets,
        include_timestamps=include_timestamps,
    )
    source_entropy_bits = float(num_keys * 8.0)

    metadata = TaskMetadata(
        task_id="M5_memory_editing_timestamped" if include_timestamps else "M5_memory_editing",
        ability="M5",
        num_writes=int(write_keys.shape[1]),
        num_queries=num_keys,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=False,
        num_classes=None,
        extra={
            "num_keys": int(num_keys),
            "num_edits": int(eff_edits),
            "key_correlation": float(key_correlation),
            "include_timestamps": bool(include_timestamps),
            "effective_items": float(num_keys),
            "source_is_exact_entropy": False,
        },
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=None,
        query_masks={
            "edited": edited_mask,
            "untouched": untouched_mask,
        },
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def generate_m6_compositional(
    batch_size: int = 8,
    num_chains: int = 6,
    key_dim: int = 16,
    value_dim: int = 16,
    seed: int = 0,
) -> Episode:
    """M6 Compositional Memory (1-hop and 2-hop chains A_i -> B_i -> C_i).

    Requires ``key_dim == value_dim``. Writes ``A_i -> B_i`` and ``B_i -> C_i``
    and queries both 1-hop (``A_i -> B_i``, ``B_i -> C_i``) and 2-hop
    (``A_i -> C_i``).

    Query masks: ``one_hop``, ``two_hop``.
    """
    if key_dim != value_dim:
        raise ValueError(
            f"M6 compositional memory requires key_dim == value_dim, got {key_dim} != {value_dim}"
        )

    gen = _make_generator(seed)
    a_vecs = _normalize(torch.randn((batch_size, num_chains, key_dim), generator=gen))
    b_vecs = _normalize(torch.randn((batch_size, num_chains, key_dim), generator=gen))
    c_vecs = _normalize(torch.randn((batch_size, num_chains, key_dim), generator=gen))

    raw_w_keys = torch.cat([a_vecs, b_vecs], dim=1)
    raw_w_vals = torch.cat([b_vecs, c_vecs], dim=1)
    w_perm = _batch_shuffle_indices(batch_size, 2 * num_chains, gen)
    write_keys = _gather_seq(raw_w_keys, w_perm)
    write_values = _gather_seq(raw_w_vals, w_perm)

    query_keys = torch.cat([a_vecs, b_vecs, a_vecs], dim=1)
    query_targets = torch.cat([b_vecs, c_vecs, c_vecs], dim=1)

    total_q = 3 * num_chains
    one_hop = torch.zeros((batch_size, total_q), dtype=torch.bool)
    two_hop = torch.zeros((batch_size, total_q), dtype=torch.bool)
    one_hop[:, : 2 * num_chains] = True
    two_hop[:, 2 * num_chains :] = True

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, query_keys, query_targets)
    source_entropy_bits = float(2 * num_chains * 8.0)

    metadata = TaskMetadata(
        task_id="M6_compositional",
        ability="M6",
        num_writes=2 * num_chains,
        num_queries=total_q,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=False,
        num_classes=None,
        extra={
            "num_chains": int(num_chains),
            "effective_items": float(2 * num_chains),
            "source_is_exact_entropy": False,
        },
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=None,
        query_masks={
            "one_hop": one_hop,
            "two_hop": two_hop,
        },
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def generate_m7_temporal(
    batch_size: int = 8,
    num_targets: int = 8,
    num_distractors: int = 24,
    key_dim: int = 16,
    value_dim: int = 16,
    seed: int = 0,
) -> Episode:
    """M7 Temporal Retention episode generator.

    Interleaves ``num_targets`` target pairs across the stream alongside
    ``num_distractors`` distractor writes, then queries all target keys with
    retention-lag masks ``early`` (largest lag), ``mid``, and ``recent``
    (smallest lag).
    """
    if num_targets < 1:
        raise ValueError(f"num_targets must be >= 1, got {num_targets}")
    if num_distractors < 0:
        raise ValueError(f"num_distractors must be >= 0, got {num_distractors}")

    gen = _make_generator(seed)
    total_writes = num_targets + num_distractors

    write_keys = _normalize(torch.randn((batch_size, total_writes, key_dim), generator=gen))
    write_values = torch.randn((batch_size, total_writes, value_dim), generator=gen) / math.sqrt(value_dim)

    if num_targets == 1:
        target_positions = torch.tensor([0], dtype=torch.long)
    else:
        raw_pos = torch.linspace(0, total_writes - 1, steps=num_targets).round().long()
        pos_list = raw_pos.tolist()
        for i in range(1, len(pos_list)):
            if pos_list[i] <= pos_list[i - 1]:
                pos_list[i] = pos_list[i - 1] + 1
        target_positions = torch.tensor(pos_list, dtype=torch.long)

    t_keys = write_keys[:, target_positions, :]
    t_vals = write_values[:, target_positions, :]

    n1 = num_targets // 3
    n2 = (2 * num_targets) // 3
    if num_targets >= 3:
        n1 = max(1, n1)
        n2 = max(n1 + 1, n2)
    early_base = torch.zeros((batch_size, num_targets), dtype=torch.bool)
    mid_base = torch.zeros((batch_size, num_targets), dtype=torch.bool)
    recent_base = torch.zeros((batch_size, num_targets), dtype=torch.bool)
    early_base[:, :n1] = True
    mid_base[:, n1:n2] = True
    recent_base[:, n2:] = True

    perm = _batch_shuffle_indices(batch_size, num_targets, gen)
    query_keys = _gather_seq(t_keys, perm)
    query_targets = _gather_seq(t_vals, perm)
    early_mask = _gather_seq(early_base, perm)
    mid_mask = _gather_seq(mid_base, perm)
    recent_mask = _gather_seq(recent_base, perm)

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, query_keys, query_targets)
    source_entropy_bits = float(num_targets * 8.0)

    metadata = TaskMetadata(
        task_id="M7_temporal",
        ability="M7",
        num_writes=total_writes,
        num_queries=num_targets,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=False,
        num_classes=None,
        extra={
            "num_targets": int(num_targets),
            "num_distractors": int(num_distractors),
            "target_positions": target_positions.tolist(),
            "total_stream_entropy_bits": float(total_writes * 8.0),
            "effective_items": float(num_targets),
            "source_is_exact_entropy": False,
        },
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=query_keys,
        query_targets=query_targets,
        metadata=metadata,
        query_labels=None,
        query_masks={
            "early": early_mask,
            "mid": mid_mask,
            "recent": recent_mask,
        },
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )


def _orthogonalize_weight_batch(w_new: torch.Tensor, w_old: torch.Tensor) -> torch.Tensor:
    """Orthogonalize each (d_k, d_v) matrix in ``w_new`` against ``w_old`` while preserving Frobenius norm."""
    flat_new = w_new.reshape(w_new.shape[0], -1)
    flat_old = w_old.reshape(w_old.shape[0], -1)
    old_norm_sq = flat_old.pow(2).sum(dim=-1, keepdim=True).clamp(min=_EPS)
    orig_norm = flat_new.norm(dim=-1, keepdim=True).clamp(min=_EPS)
    proj = ((flat_new * flat_old).sum(dim=-1, keepdim=True) / old_norm_sq) * flat_old
    orth = flat_new - proj
    orth_norm = orth.norm(dim=-1, keepdim=True).clamp(min=_EPS)
    return (orth * (orig_norm / orth_norm)).reshape_as(w_new)


def generate_m8_rule_shift(
    batch_size: int = 8,
    num_phase1: int = 24,
    num_phase2: int = 24,
    num_test_id: int = 12,
    num_test_ood: int = 12,
    key_dim: int = 8,
    value_dim: int = 8,
    world: str = "linear",
    noise_std: float = 0.0,
    seed: int = 0,
) -> Episode:
    """M8 Non-Stationary Rule-Shift Latent World benchmark.

    Streams ``num_phase1`` observations from hidden rule ``f_{z1}(x)`` followed
    by ``num_phase2`` observations from a brand-new orthogonal rule ``f_{z2}(x)``
    (supporting ``world="linear"`` and ``world="polynomial"``).

    Queries include seen Phase-2 points (``seen_phase2``), unseen ID test points
    under the new rule (``new_rule_id``), and unseen OOD test points under the
    new rule (``new_rule_ood``). Also records ``old_rule_targets`` in
    ``metadata.extra`` so ``evaluate_episode`` quantifies adaptation vs. stale
    Phase-1 retention.
    """
    if world not in ("linear", "polynomial"):
        raise ValueError(f"Unknown M8 world {world!r}; expected 'linear' or 'polynomial'")

    gen = _make_generator(seed)
    scale_x = 1.0 / math.sqrt(key_dim)

    x_p1 = torch.randn((batch_size, num_phase1, key_dim), generator=gen) * scale_x
    x_p2 = torch.randn((batch_size, num_phase2, key_dim), generator=gen) * scale_x
    x_id = torch.randn((batch_size, num_test_id, key_dim), generator=gen) * scale_x
    ood_shift = torch.randn((batch_size, 1, key_dim), generator=gen) * (0.35 * scale_x)
    x_ood = torch.randn((batch_size, num_test_ood, key_dim), generator=gen) * (1.8 * scale_x) + ood_shift

    x_query = torch.cat([x_p2, x_id, x_ood], dim=1)

    if world == "linear":
        w1 = torch.randn((batch_size, key_dim, value_dim), generator=gen) / math.sqrt(value_dim)
        b1 = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))

        w2_raw = torch.randn((batch_size, key_dim, value_dim), generator=gen) / math.sqrt(value_dim)
        w2 = _orthogonalize_weight_batch(w2_raw, w1)
        b2 = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))

        def _eval_rule(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.bmm(x, w) + b

        y_p1 = _eval_rule(x_p1, w1, b1)
        y_p2 = _eval_rule(x_p2, w2, b2)
        y_q_new = _eval_rule(x_query, w2, b2)
        y_q_old = _eval_rule(x_query, w1, b1)
        struct_vecs = key_dim + 1

    else:  # polynomial
        w1_a = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(0.5 / value_dim)
        w2_a = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(0.5 / (key_dim * value_dim))
        b_a = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))

        w1_b_raw = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(0.5 / value_dim)
        w2_b_raw = torch.randn((batch_size, key_dim, value_dim), generator=gen) * math.sqrt(
            0.5 / (key_dim * value_dim)
        )
        w1_b = _orthogonalize_weight_batch(w1_b_raw, w1_a)
        w2_b = _orthogonalize_weight_batch(w2_b_raw, w2_a)
        b_b = torch.randn((batch_size, 1, value_dim), generator=gen) * (0.25 / math.sqrt(value_dim))

        def _eval_poly(
            x: torch.Tensor, w_lin: torch.Tensor, w_quad: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            quad = (key_dim * (x ** 2) - 1.0) / math.sqrt(2.0)
            return torch.bmm(x, w_lin) + torch.bmm(quad, w_quad) + bias

        y_p1 = _eval_poly(x_p1, w1_a, w2_a, b_a)
        y_p2 = _eval_poly(x_p2, w1_b, w2_b, b_b)
        y_q_new = _eval_poly(x_query, w1_b, w2_b, b_b)
        y_q_old = _eval_poly(x_query, w1_a, w2_a, b_a)
        struct_vecs = 2 * key_dim + 1

    if noise_std > 0.0:
        y_p1 = y_p1 + float(noise_std) * torch.randn(y_p1.shape, generator=gen) / math.sqrt(value_dim)
        y_p2 = y_p2 + float(noise_std) * torch.randn(y_p2.shape, generator=gen) / math.sqrt(value_dim)

    write_keys = torch.cat([x_p1, x_p2], dim=1)
    write_values = torch.cat([y_p1, y_p2], dim=1)

    total_queries = num_phase2 + num_test_id + num_test_ood
    seen_phase2 = torch.zeros((batch_size, total_queries), dtype=torch.bool)
    new_rule_id = torch.zeros((batch_size, total_queries), dtype=torch.bool)
    new_rule_ood = torch.zeros((batch_size, total_queries), dtype=torch.bool)
    seen_phase2[:, :num_phase2] = True
    new_rule_id[:, num_phase2 : num_phase2 + num_test_id] = True
    new_rule_ood[:, num_phase2 + num_test_id :] = True

    effective_items = max(1, min(num_phase2, struct_vecs))
    bits_per_effective_vec = float(max(8, 2 * value_dim))
    source_entropy_bits = float(effective_items * bits_per_effective_vec)

    raw_write, raw_query = _make_raw_tokens(write_keys, write_values, x_query, y_q_new)
    metadata = TaskMetadata(
        task_id=f"M8_rule_shift_{world}",
        ability="M8",
        num_writes=num_phase1 + num_phase2,
        num_queries=total_queries,
        key_dim=key_dim,
        value_dim=value_dim,
        source_entropy_bits=source_entropy_bits,
        is_discrete=False,
        num_classes=None,
        extra={
            "world": world,
            "num_phase1": int(num_phase1),
            "num_phase2": int(num_phase2),
            "noise_std": float(noise_std),
            "old_rule_targets": y_q_old,
            "effective_items": float(effective_items),
            "source_is_exact_entropy": False,
        },
    )
    return Episode(
        write_keys=write_keys,
        write_values=write_values,
        query_keys=x_query,
        query_targets=y_q_new,
        metadata=metadata,
        query_labels=None,
        query_masks={
            "seen_phase2": seen_phase2,
            "new_rule_id": new_rule_id,
            "new_rule_ood": new_rule_ood,
        },
        raw_write_tokens=raw_write,
        raw_query_tokens=raw_query,
    )
