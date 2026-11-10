"""Small, deterministic statistical primitives used by evaluation reports."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def paired_bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 10000,
    seed: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Return the mean and percentile bootstrap CI for paired scenario effects."""

    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")
    if array.size == 0:
        return (None, None, None)
    mean = float(array.mean())
    if array.size < 2 or float(array.std(ddof=1)) == 0.0:
        return (mean, None, None)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    bootstrap_means = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(bootstrap_means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return (mean, float(low), float(high))
