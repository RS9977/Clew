"""Bootstrap resampling of training programs for the members of the cost-model ensemble."""
from __future__ import annotations

import random


def bootstrap_resample_programs(unique_prog_ids: list[int], seed: int) -> list[int]:
    """Classic bootstrap: resample program IDs with replacement.

    Args:
        unique_prog_ids: List of unique program IDs (e.g., [1, 2, 3, 4, 5]).
        seed: Seed for reproducibility (passed to random.Random).

    Returns:
        A resampled list of the same length, with elements drawn with replacement.
    """
    rng = random.Random(seed)
    return rng.choices(unique_prog_ids, k=len(unique_prog_ids))
