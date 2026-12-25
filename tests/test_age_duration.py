"""Tests for Task 1 (age vs fixation duration).

Uses the synthetic data, which has a built-in U-shaped age -> duration
relationship, so the quadratic coefficient should come out positive and
significant. The models consume the cleaned (merged) frame, exposed as ``clean``.
"""

import numpy as np
import pandas as pd
import pytest

from eye_tracking import age_duration


def test_mean_duration_by_age_windows_and_aggregates(clean) -> None:
    by_age = age_duration.mean_duration_by_age(clean)
    assert {"age", "mean_duration", "n_fixations"}.issubset(by_age.columns)
    assert by_age["age"].is_unique
    # Window is 8 < age < 60.
    assert by_age["age"].min() > 8
    assert by_age["age"].max() < 60


def test_quadratic_finds_u_shape(clean) -> None:
    by_age = age_duration.mean_duration_by_age(clean)
    summary = age_duration.age_duration_summary(by_age)
    assert summary.beta2 > 0
    assert summary.beta2_pvalue < 0.05
    assert summary.supports_u_shape
    assert summary.n_ages == len(by_age)


def test_wald_summary_on_pure_quadratic() -> None:
    # A hand-built U-shape: duration = 0.3 + 0.001*(age-40)^2.
    ages = np.arange(10, 70)
    durations = 0.3 + 0.001 * (ages - 40) ** 2
    by_age = pd.DataFrame({"age": ages, "mean_duration": durations, "n_fixations": 1})
    summary = age_duration.age_duration_summary(by_age)
    assert summary.beta2 == pytest.approx(0.001, rel=1e-3)
    assert summary.supports_u_shape


def test_fit_quadratic_and_linear_differ_in_terms(clean) -> None:
    by_age = age_duration.mean_duration_by_age(clean)
    quad = age_duration.fit_quadratic(by_age)
    linear = age_duration.fit_linear(by_age)
    assert "age_sq" in quad.params.index
    assert "age_sq" not in linear.params.index
