from __future__ import annotations

import pytest


def test_paired_bootstrap_mean_ci_is_deterministic() -> None:
    from deck_rl.stats import paired_bootstrap_mean_ci

    values = [-2.0, -1.5, -1.0, -1.5]
    first = paired_bootstrap_mean_ci(values, resamples=1000, seed=42)
    second = paired_bootstrap_mean_ci(values, resamples=1000, seed=42)

    assert first == second
    assert first[0] == pytest.approx(-1.5)
    assert first[1] is not None and first[2] is not None
    assert first[2] < 0.0


def test_paired_bootstrap_mean_ci_marks_small_and_zero_variance_input_unestimated() -> None:
    from deck_rl.stats import paired_bootstrap_mean_ci

    assert paired_bootstrap_mean_ci([]) == (None, None, None)
    assert paired_bootstrap_mean_ci([1.0]) == (1.0, None, None)
    assert paired_bootstrap_mean_ci([-2.0, -2.0]) == (-2.0, None, None)

    with pytest.raises(ValueError, match="resamples must be positive"):
        paired_bootstrap_mean_ci([1.0, 2.0], resamples=0)
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_mean_ci([1.0, float("nan")])
