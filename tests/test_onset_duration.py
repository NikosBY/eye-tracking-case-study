"""Tests for Task 2 (onset vs fixation duration) on the synthetic data."""

import numpy as np
import pandas as pd
import pytest

from eye_tracking import onset_duration


def test_restrict_to_valid_window_drops_tail(clean) -> None:
    full = clean
    windowed = onset_duration.restrict_to_valid_window(full, onset_max=8.0)
    assert (windowed["onset"] < 8.0).all()
    assert (windowed["duration"] > 0).all()
    assert len(windowed) <= len(full)


def test_median_duration_by_onset_bins_and_is_numeric(clean) -> None:
    binned = onset_duration.median_duration_by_onset(clean, n_bins=20)
    assert {"onset", "duration"}.issubset(binned.columns)
    assert np.issubdtype(binned["onset"].dtype, np.number)
    assert (binned["duration"] > 0).all()
    assert len(binned) <= 20


def test_onset_glm_finds_increasing_trend(clean) -> None:
    binned = onset_duration.median_duration_by_onset(clean)
    glm = onset_duration.fit_onset_glm(binned)
    # Synthetic data has a positive onset effect.
    assert glm.params["onset"] > 0
    assert glm.pvalues["onset"] < 0.05


def test_onset_glm_requires_enough_bins() -> None:
    tiny = pd.DataFrame({"onset": [1.0], "duration": [0.2]})
    with pytest.raises(ValueError):
        onset_duration.fit_onset_glm(tiny)


def test_phase_comparison_two_sided(clean) -> None:
    res = onset_duration.phase_comparison(clean, early_threshold=4.0)
    assert 0.0 <= res.t_pvalue <= 1.0
    assert 0.0 <= res.u_pvalue <= 1.0
    assert np.isfinite(res.t_stat)
    assert np.isfinite(res.early_mean) and np.isfinite(res.late_mean)


def test_per_participant_slope_clusters() -> None:
    # Build a deterministic per-participant pattern: one increases, one decreases.
    rows = []
    for pid, sign in [("p_inc", 1), ("p_dec", -1)]:
        onset = np.linspace(0, 7, 10)
        duration = 0.2 + sign * 0.02 * onset
        for o, d in zip(onset, duration, strict=False):
            rows.append({"id": pid, "onset": o, "duration": d})
    fixations = pd.DataFrame(rows)
    slopes = onset_duration.per_participant_slope(fixations, min_fixations=3)
    assert set(slopes["id"]) == {"p_inc", "p_dec"}
    assert slopes.loc[slopes["id"] == "p_inc", "cluster"].iloc[0] == "increasing"
    assert slopes.loc[slopes["id"] == "p_dec", "cluster"].iloc[0] == "decreasing"
    assert (slopes["p_value"] < 0.05).all()


def test_per_participant_slope_skips_sparse_participants() -> None:
    rows = []
    for o, d in zip([0.0, 1.0, 2.0], [0.2, 0.22, 0.24], strict=False):
        rows.append({"id": "ok", "onset": o, "duration": d})
    rows.append({"id": "sparse", "onset": 1.0, "duration": 0.2})  # only 1 fixation
    fixations = pd.DataFrame(rows)
    slopes = onset_duration.per_participant_slope(fixations, min_fixations=3)
    assert list(slopes["id"]) == ["ok"]


def test_cluster_association_empty_without_significant() -> None:
    slopes = pd.DataFrame(
        {"id": ["a"], "slope": [0.0], "p_value": [0.9], "cluster": ["increasing"]}
    )
    fixations = pd.DataFrame({"id": ["a"], "gender": ["MALE"], "age": [30]})
    assert onset_duration.cluster_association(slopes, fixations).empty
