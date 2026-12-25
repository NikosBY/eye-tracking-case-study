"""Task 1: the relationship between age and fixation duration.

The study's hypothesis is that fixation duration *decreases* with age during
childhood and *increases* later in life, i.e. a U-shaped (quadratic) relation:

    duration = beta_0 + beta_1 * age + beta_2 * age^2 + epsilon

The test is on the quadratic coefficient: ``beta_2 > 0`` supports the U-shape.
Because the raw data has many fixations per person, we first collapse to one row
per age (mean duration), then fit an OLS model and run a Wald test on ``age_sq``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True)
class QuadraticResult:
    """The Task 1 fit: the quadratic coefficient and its Wald-test outcome."""

    beta2: float
    beta2_pvalue: float
    beta1: float
    beta1_pvalue: float
    supports_u_shape: bool
    n_ages: int


def mean_duration_by_age(
    fixations: pd.DataFrame, min_age: int = 8, max_age: int = 60
) -> pd.DataFrame:
    """Collapse fixations to the mean duration per age within the age window.

    The window ``min_age..max_age`` trims the tails where the Dutch demographic
    sample is sparse (the analysis in the paper used 8 < age < 60).
    """
    window = fixations[(fixations["age"] > min_age) & (fixations["age"] < max_age)]
    return (
        window.groupby("age", as_index=False)
        .agg(mean_duration=("duration", "mean"), n_fixations=("duration", "count"))
    )


def _ols(frame: pd.DataFrame, terms: list[str]):
    x = sm.add_constant(frame[terms])
    y = frame["mean_duration"]
    return sm.OLS(y, x).fit()


def fit_quadratic(by_age: pd.DataFrame) -> sm.RegressionResults:
    """Fit the quadratic model ``mean_duration ~ age + age^2``."""
    frame = by_age.assign(age_sq=by_age["age"] ** 2)
    return _ols(frame, ["age", "age_sq"])


def fit_linear(by_age: pd.DataFrame) -> sm.RegressionResults:
    """Fit the linear model ``mean_duration ~ age`` (baseline for comparison)."""
    return _ols(by_age, ["age"])


def age_duration_summary(by_age: pd.DataFrame, alpha: float = 0.05) -> QuadraticResult:
    """Fit both models and run the Wald test on the quadratic coefficient.

    ``supports_u_shape`` is True when ``beta_2`` is positive and significant
    (``p < alpha``), i.e. the paper's alternative hypothesis (a U-shape) is
    supported over the null.
    """
    quad = fit_quadratic(by_age)
    linear = fit_linear(by_age)
    beta2 = float(quad.params["age_sq"])
    beta2_p = float(quad.pvalues["age_sq"])
    return QuadraticResult(
        beta2=beta2,
        beta2_pvalue=beta2_p,
        beta1=float(linear.params["age"]),
        beta1_pvalue=float(linear.pvalues["age"]),
        supports_u_shape=bool(beta2 > 0 and beta2_p < alpha),
        n_ages=int(len(by_age)),
    )
