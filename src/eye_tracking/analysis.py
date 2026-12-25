"""Command-line interface for the eye-tracking case study.

Runs Task 1 (age vs duration) and Task 2 (onset vs duration) on the NEMO 2023
dataset and writes figures + a JSON summary to ``--output-dir``. Data files can be
local paths or https URLs (the preprocessed dataset is public).

Example:

    uv run et-cs1 --fixations data/compiled_fixations.csv \
        --participants data/participant_info.csv \
        --output-dir artifacts
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / CI-safe
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from . import age_duration, onset_duration  # noqa: E402
from .data import (  # noqa: E402
    FIXATIONS_URL,
    PARTICIPANT_INFO_URL,
    load_fixations,
    load_participant_info,
    merge_and_clean,
)


def _save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _task1(fixations: pd.DataFrame, participants: pd.DataFrame, out: Path) -> dict:
    clean = merge_and_clean(fixations, participants)
    by_age = age_duration.mean_duration_by_age(clean)
    quad = age_duration.fit_quadratic(by_age)
    summary = age_duration.age_duration_summary(by_age)
    results = {
        "quadratic_beta2": summary.beta2,
        "quadratic_beta2_pvalue": summary.beta2_pvalue,
        "supports_u_shape": summary.supports_u_shape,
        "linear_beta1": summary.beta1,
        "linear_beta1_pvalue": summary.beta1_pvalue,
        "n_ages": summary.n_ages,
    }
    grid = sm.add_constant(by_age.assign(age_sq=by_age["age"] ** 2)[["age", "age_sq"]])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(by_age["age"], by_age["mean_duration"], s=25, label="Mean duration by age")
    ax.plot(by_age["age"], quad.predict(grid), color="red", label="Quadratic fit")
    ax.set_xlabel("Age")
    ax.set_ylabel("Mean fixation duration (s)")
    ax.set_title("Age vs mean fixation duration (quadratic fit)")
    ax.legend()
    _save_figure(fig, out / "age_duration.pdf")
    return results


def _task2(fixations: pd.DataFrame, participants: pd.DataFrame, out: Path) -> dict:
    clean = merge_and_clean(fixations, participants)
    binned = onset_duration.median_duration_by_onset(clean)
    glm = onset_duration.fit_onset_glm(binned)
    results = {
        "glm_beta1_onset": float(glm.params["onset"]),
        "glm_beta1_pvalue": float(glm.pvalues["onset"]),
        "glm_beta2_onset_sq": float(glm.params["I(onset ** 2)"]),
        "glm_beta2_pvalue": float(glm.pvalues["I(onset ** 2)"]),
        "n_bins": int(len(binned)),
    }
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(binned["onset"], binned["duration"], s=25, label="Median duration per onset bin")
    ax.plot(binned["onset"], glm.predict(binned), color="red", label="GLM fit")
    ax.set_xlabel("Onset (s)")
    ax.set_ylabel("Median fixation duration (s)")
    ax.set_title("Onset vs median fixation duration")
    ax.legend()
    _save_figure(fig, out / "onset_duration.pdf")

    phase = onset_duration.phase_comparison(clean)
    results["phase"] = asdict(phase)

    slopes = onset_duration.per_participant_slope(clean)
    results["per_participant"] = {
        "n_participants_modeled": int(len(slopes)),
        "n_increasing": int((slopes["cluster"] == "increasing").sum()),
        "n_decreasing": int((slopes["cluster"] == "decreasing").sum()),
        "n_significant_increasing": int(
            ((slopes["p_value"] < 0.05) & (slopes["cluster"] == "increasing")).sum()
        ),
        "n_significant_decreasing": int(
            ((slopes["p_value"] < 0.05) & (slopes["cluster"] == "decreasing")).sum()
        ),
    }
    association = onset_duration.cluster_association(slopes, clean)
    if not association.empty:
        results["cluster_association"] = association.to_dict(orient="index")
    return results


def run(fixations: str, participants: str, output_dir: Path) -> dict:
    fixations_df = load_fixations(fixations)
    participant_df = load_participant_info(participants)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "task1_age": _task1(fixations_df, participant_df, output_dir),
        "task2_onset": _task2(fixations_df, participant_df, output_dir),
    }
    (output_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Eye-tracking Case Study 1 analysis.")
    parser.add_argument("--fixations", default=str(Path("data") / "compiled_fixations.csv"))
    parser.add_argument("--participants", default=PARTICIPANT_INFO_URL)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    run(args.fixations, args.participants, args.output_dir)


# Re-exported for convenience in the notebook.
__all__ = ["run", "main", "FIXATIONS_URL", "PARTICIPANT_INFO_URL"]
