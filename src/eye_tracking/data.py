"""Loading and cleaning the NEMO 2023 eye-tracking dataset.

Two files are merged on the participant ``ID``:

* ``compiled_fixations.csv`` - one row per fixation (``onset``, ``duration``,
  ``offset``, coordinates, ``ID``, ``Order``).
* ``participant_info.csv`` - one row per participant (``ID``, ``Gender``, ``DoB``,
  ``Valid``, ``Valid Freeviewing``, ROI labels).

The study was run in 2023, so ``age = 2023 - DoB``. Observations flagged invalid in
either ``Valid`` or ``Valid Freeviewing`` are dropped, and participants born in the
default year ``2000`` (a prompt artifact in the original study) are dropped from
age-dependent analyses.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

STUDY_YEAR = 2023
DEFAULT_DOB = 2000  # default year from the original study prompt

# Canonical remote locations (the preprocessed dataset is also on OSF: osf.io/sk4fr).
FIXATIONS_URL = (
    "https://raw.githubusercontent.com/AlexeyOm/eye-tracking/refs/heads/main/"
    "compiled_fixations.csv"
)
PARTICIPANT_INFO_URL = (
    "https://raw.githubusercontent.com/AlexeyOm/eye-tracking/refs/heads/main/"
    "participant_info.csv"
)

# Columns the downstream analyses actually use.
_FIXATION_COLS = ["id", "onset", "duration", "offset", "order"]
_PARTICIPANT_COLS = ["id", "gender", "dob", "valid", "valid freeviewing"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names and drop a leading unnamed index column."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "" in df.columns:
        df = df.drop(columns=[""])
    return df


def _read_any(path: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Read a CSV from a path/URL, or pass through an existing DataFrame."""
    if isinstance(path, pd.DataFrame):
        return path
    if str(path).startswith(("http://", "https://")):
        return pd.read_csv(path)
    return pd.read_csv(Path(path))


def load_fixations(path: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load ``compiled_fixations.csv`` (path, URL, or frame) and normalize columns."""
    return _normalize(_read_any(path))


def load_participant_info(path: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load ``participant_info.csv`` (path, URL, or frame) and normalize columns."""
    return _normalize(_read_any(path))


def merge_and_clean(
    fixations: pd.DataFrame,
    participant_info: pd.DataFrame,
    study_year: int = STUDY_YEAR,
    drop_default_dob: bool = True,
) -> pd.DataFrame:
    """Merge fixations with participant info and return a clean analysis frame.

    Returns one row per *valid* fixation with columns ``id``, ``age``, ``gender``,
    ``onset``, ``duration``. Rows are dropped when ``valid``/``valid freeviewing``
    are false, and (by default) when the participant was born in ``DEFAULT_DOB``.
    """
    # Merge only the participant attributes we need to avoid duplicate columns
    # (both files carry an `index`/`order` style column).
    wanted = ["gender", "dob", "valid", "valid freeviewing"]
    participant_cols = [c for c in wanted if c in participant_info.columns]
    merged = fixations.merge(participant_info[["id"] + participant_cols], on="id", how="inner")

    # Age from date of birth.
    merged = merged.assign(age=study_year - merged["dob"])

    # Keep only valid viewers.
    merged = merged[merged["valid"].astype(str).str.lower() == "true"]
    merged = merged[merged["valid freeviewing"].astype(str).str.lower() == "true"]

    if drop_default_dob:
        merged = merged[merged["dob"] != DEFAULT_DOB]

    out_cols = ["id", "age", "gender"]
    out_cols += [c for c in ["onset", "duration", "offset"] if c in merged.columns]
    return merged[out_cols].copy().reset_index(drop=True)


def age_distribution(
    participant_info: pd.DataFrame,
    drop_default_dob: bool = True,
) -> pd.DataFrame:
    """Count participants per year of birth (optionally excluding the default year)."""
    info = participant_info
    if drop_default_dob:
        info = info[info["dob"] != DEFAULT_DOB]
    return info.groupby("dob").size().rename("participants").reset_index()
