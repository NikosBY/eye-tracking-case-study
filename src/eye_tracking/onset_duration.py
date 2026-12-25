"""Task 2: systematic patterns of fixation duration over the viewing period.

The raw data is biased near the end of the 10 s trial (fixations are cut off at
the limit, pushing durations down), so analyses use fixations that *start* before
``onset_max`` (8 s in the paper). The core findings:

* Duration tends to **increase** with onset (linear term significant, quadratic
  not) when the onset range is binned and a GLM is fit on bin medians.
* Fitting a model per participant splits people into two clusters - an
  *increasing* trend (majority) and a *decreasing* trend (minority) - and the
  paper found the clusters are not meaningfully explained by age or gender.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, ttest_ind

ONSET_MAX = 8.0
EARLY_THRESHOLD = 5.0
N_ONSET_BINS = 50


def restrict_to_valid_window(fixations: pd.DataFrame, onset_max: float = ONSET_MAX) -> pd.DataFrame:
    """Keep fixations that start within the unbiased window and have sensible values."""
    return fixations[
        (fixations["onset"] < onset_max)
        & (fixations["onset"] >= 0)
        & (fixations["duration"] > 0)
    ].copy()


def median_duration_by_onset(
    fixations: pd.DataFrame,
    n_bins: int = N_ONSET_BINS,
    onset_max: float = ONSET_MAX,
) -> pd.DataFrame:
    """Bin onset into ``n_bins`` and return the median duration of each bin.

    The returned frame has a numeric ``onset`` (right edge of each bin) and
    ``duration`` (the bin median), ready for the GLM fit.
    """
    frame = restrict_to_valid_window(fixations, onset_max)
    frame["onset_bin"] = pd.cut(frame["onset"], bins=n_bins)
    binned = (
        frame.groupby("onset_bin", observed=False)["duration"]
        .median()
        .reset_index()
    )
    binned = binned.dropna(subset=["duration"])
    binned["onset"] = binned["onset_bin"].apply(lambda iv: iv.right).astype(float)
    return binned[["onset", "duration"]]


def fit_onset_glm(binned: pd.DataFrame) -> sm.GLMResults:
    """Fit ``duration ~ onset + I(onset**2)`` on the binned medians (the paper's model)."""
    if len(binned) < 4:
        raise ValueError("need at least 4 non-empty onset bins to fit the GLM")
    return smf.glm("duration ~ onset + I(onset**2)", data=binned).fit()


@dataclass(frozen=True)
class PhaseComparison:
    """Result of the early-vs-late phase comparison."""

    early_mean: float
    late_mean: float
    t_stat: float
    t_pvalue: float
    u_stat: float
    u_pvalue: float


def phase_comparison(
    fixations: pd.DataFrame,
    early_threshold: float = EARLY_THRESHOLD,
    onset_max: float = ONSET_MAX,
) -> PhaseComparison:
    """Compare fixation duration in the early vs late phase of the trial.

    Early = onset < ``early_threshold``; late = onset in ``[early_threshold, onset_max)``.
    Reports both a two-sample t-test and a Mann-Whitney U test.
    """
    frame = restrict_to_valid_window(fixations, onset_max)
    early = frame.loc[frame["onset"] < early_threshold, "duration"]
    late = frame.loc[frame["onset"] >= early_threshold, "duration"]
    if len(early) < 2 or len(late) < 2:
        raise ValueError("need at least 2 fixations in each phase")
    t_stat, t_p = ttest_ind(early, late)
    u_stat, u_p = mannwhitneyu(early, late, alternative="two-sided")
    return PhaseComparison(
        early_mean=float(early.mean()),
        late_mean=float(late.mean()),
        t_stat=float(t_stat),
        t_pvalue=float(t_p),
        u_stat=float(u_stat),
        u_pvalue=float(u_p),
    )


def per_participant_slope(
    fixations: pd.DataFrame,
    min_fixations: int = 3,
    onset_max: float = ONSET_MAX,
) -> pd.DataFrame:
    """Fit ``duration ~ onset`` for each participant; return slope and its p-value.

    Participants with fewer than ``min_fixations`` fixations are skipped (not
    enough data for a stable slope). Returns a frame with columns
    ``id, slope, p_value, cluster`` where ``cluster`` is ``"increasing"`` /
    ``"decreasing"`` for the sign of the (significant) slope.
    """
    frame = restrict_to_valid_window(fixations, onset_max)
    rows = []
    for participant_id, sub in frame.groupby("id"):
        if len(sub) < min_fixations or sub["onset"].nunique() < 2:
            continue
        x = sm.add_constant(sub[["onset"]])
        y = sub["duration"]
        model = sm.OLS(y, x).fit()
        rows.append(
            {
                "id": participant_id,
                "slope": float(model.params["onset"]),
                "p_value": float(model.pvalues["onset"]),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["cluster"] = np.where(result["slope"] > 0, "increasing", "decreasing")
    return result


def cluster_association(
    slopes: pd.DataFrame,
    fixations: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Cross-tabulate the significant slope clusters against gender and age.

    The paper expected (and did not find) a meaningful split by demographic. This
    returns the proportion of each cluster that is male/female and the mean age per
    cluster, so the (lack of) association is easy to verify.
    """
    significant = slopes[(slopes["p_value"] < alpha)].dropna(subset=["cluster"])
    if significant.empty:
        return pd.DataFrame()
    info = fixations[["id", "gender", "age"]].drop_duplicates()
    joined = significant.merge(info, on="id", how="left")
    joined["gender"] = joined["gender"].str.upper()
    gender_share = (
        joined.groupby("cluster")["gender"].value_counts(normalize=True).unstack(fill_value=0)
    )
    age_mean = joined.groupby("cluster")["age"].mean().rename("mean_age")
    return gender_share.join(age_mean)
