"""Shared synthetic fixture: a tiny NEMO-style dataset for hermetic tests.

Mimics the *raw* files (uppercase headers, a leading index column) so the loaders
are exercised too. Builds a small fixations frame and a participant_info frame
with a known U-shaped age -> duration relationship and an onset -> duration
increase, so the statistical functions can be checked without the 16 MB real
dataset or any network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

RNG = np.random.default_rng(7)


def make_raw_synthetic(n_participants: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(fixations, participant_info)`` DataFrames with raw-style columns."""
    participants = []
    for pid in range(n_participants):
        dob = int(RNG.integers(1953, 2016))  # age 7..70 in 2023
        gender = "MALE" if pid % 2 == 0 else "FEMALE"
        participants.append(
            {
                "ID": f"pid{pid}",
                "Gender": gender,
                "DoB": dob,
                "Valid": "True",
                "Valid Freeviewing": "True",
            }
        )
    info = pd.DataFrame(participants)
    info.insert(0, "", range(len(info)))  # mimic the leading index column

    rows = []
    for _, p in info.iterrows():
        age = 2023 - p["DoB"]
        n_fix = int(RNG.integers(20, 60))
        onset = RNG.uniform(0, 8, size=n_fix)
        # U-shape in age (min ~30) + a clear increase with onset, so Task 2's
        # onset GLM coefficient is detectable over the age-driven spread.
        base = 0.2 + 0.0005 * (age - 30) ** 2
        duration = base + 0.05 * onset + RNG.normal(0, 0.02, size=n_fix)
        duration = np.clip(duration, 0.05, None)
        for o, d in zip(onset, duration, strict=False):
            rows.append({"onset": o, "duration": d, "offset": o + d, "ID": p["ID"], "Order": 1})
    fixations = pd.DataFrame(rows)
    fixations.insert(0, "", range(len(fixations)))
    return fixations, info


@pytest.fixture
def raw_synthetic():
    """The raw (uppercase, indexed) synthetic frames, as they come from disk."""
    return make_raw_synthetic()


@pytest.fixture
def synthetic_data(raw_synthetic):
    """(fixations, participant_info) already passed through the loaders (lowercase)."""
    from eye_tracking.data import load_fixations, load_participant_info

    fixations, info = raw_synthetic
    return load_fixations(fixations), load_participant_info(info)


@pytest.fixture
def clean(synthetic_data):
    """The merged, valid, age-computed analysis frame (what the models consume)."""
    from eye_tracking.data import merge_and_clean

    fixations, info = synthetic_data
    return merge_and_clean(fixations, info)
