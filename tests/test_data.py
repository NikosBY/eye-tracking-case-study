"""Tests for data loading/cleaning against a synthetic NEMO-style dataset."""

from eye_tracking.data import (
    age_distribution,
    load_fixations,
    load_participant_info,
    merge_and_clean,
)


def test_loaders_lowercase_and_drop_index_column(raw_synthetic) -> None:
    fixations, info = raw_synthetic
    f = load_fixations(fixations)
    i = load_participant_info(info)
    assert "id" in f.columns and "duration" in f.columns
    assert "dob" in i.columns and "gender" in i.columns
    assert "" not in f.columns and "" not in i.columns


def test_merge_and_clean_drops_invalid_and_default_dob(synthetic_data) -> None:
    fixations, info = synthetic_data
    # Add one default-DOB (2000) participant and one invalid participant.
    info.loc[len(info)] = ["pidDefault", "MALE", 2000, "True", "True"]
    info.loc[len(info)] = ["pidInvalid", "FEMALE", 1990, "False", "True"]
    fixations.loc[len(fixations)] = {
        "onset": 1.0, "duration": 0.3, "offset": 1.3, "id": "pidDefault"
    }
    fixations.loc[len(fixations)] = {
        "onset": 1.0, "duration": 0.3, "offset": 1.3, "id": "pidInvalid"
    }

    clean = merge_and_clean(fixations, info)

    assert "pidDefault" not in clean["id"].values
    assert "pidInvalid" not in clean["id"].values
    assert (clean["age"] > 0).all()
    assert {"id", "age", "gender", "onset", "duration"}.issubset(clean.columns)


def test_merge_and_clean_keeps_all_valid_non_default(synthetic_data) -> None:
    fixations, info = synthetic_data
    clean = merge_and_clean(fixations, info, drop_default_dob=False)
    # All synthetic participants are valid and non-default, so none are dropped.
    assert len(clean) == len(fixations)


def test_age_distribution_counts_per_dob(synthetic_data) -> None:
    fixations, info = synthetic_data
    dist = age_distribution(info, drop_default_dob=False)
    assert dist["participants"].sum() == len(info)
    assert {"dob", "participants"}.issubset(dist.columns)
    # By default the default-DOB (2000) participants are excluded.
    default_dropped = age_distribution(info)
    assert default_dropped["participants"].sum() <= len(info)
