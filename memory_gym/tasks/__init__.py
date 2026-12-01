"""Procedural tasks (M1-M8) and information-theoretic metrics for MemoryGym."""

from memory_gym.tasks.generators import (
    generate_m1_associative,
    generate_m1_shannon_cliff,
    generate_m2_pattern_completion,
    generate_m3_compression,
    generate_m4_latent_world,
    generate_m5_memory_editing,
    generate_m6_compositional,
    generate_m7_temporal,
    generate_m8_rule_shift,
)
from memory_gym.tasks.metrics import (
    compute_pareto_frontier,
    evaluate_episode,
    gaussian_rate_distortion,
)

__all__ = [
    "generate_m1_associative",
    "generate_m1_shannon_cliff",
    "generate_m2_pattern_completion",
    "generate_m3_compression",
    "generate_m4_latent_world",
    "generate_m5_memory_editing",
    "generate_m6_compositional",
    "generate_m7_temporal",
    "generate_m8_rule_shift",
    "evaluate_episode",
    "gaussian_rate_distortion",
    "compute_pareto_frontier",
]
