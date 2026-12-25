# Eye-Tracking Case Study 1 — Age & Viewing-Time Effects on Fixation Duration

Case Study 1 (M.Sc. Data Science, *Case Studies*): an analysis of whether fixation
duration depends on a person's **age** or on **where in the 10-second trial** the
fixation begins. The data is the 2023 NEMO Amsterdam study (Strauch et al., 2023),
where visitors viewed a feature-rich image for 10 s while an eye-tracker recorded
their fixations. This is the original notebook refactored into a small, testable
package.

> **Coursework portfolio project.** The analysis is statistical, not a claim about
> any individual. See the note on *reproducibility* below — one of the two headline
> findings from the original paper does **not** reproduce on today's public data.

## The two tasks

**Task 1 — age vs duration.** Collapse fixations to the mean duration per age, fit
`duration ~ age + age²`, and run a Wald test on the quadratic term. A positive,
significant `β₂` supports a U-shape (durations fall through childhood, rise later).

**Task 2 — onset vs duration.** The raw data is biased near the 10 s cutoff
(fixations are cut off, shortening late durations), so only fixations that *start*
before 8 s are used. Bin onset, fit a GLM on bin medians, compare early vs late
phases, and fit a model per participant to look for systematic per-person trends.

## Layout

```
src/eye_tracking/
├── data.py            # load + clean (merge, age, validity, default-DOB filter)
├── age_duration.py    # Task 1: per-age means, quadratic/linear OLS, Wald test
├── onset_duration.py  # Task 2: onset bins, GLM, phase test, per-participant slopes
└── analysis.py        # CLI (et-cs1): runs both tasks, writes figures + JSON
```

## Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync          # adds pandas, numpy, scipy, statsmodels, seaborn, matplotlib
uv sync --dev    # adds pytest + ruff
```

## Data

Two files (both public; `compiled_fixations.csv` is ~16 MB so it is not committed):

| File | Source |
|------|--------|
| `compiled_fixations.csv` | local copy, or the public GitHub raw URL |
| `participant_info.csv` | the public GitHub raw URL (small) |

The full preprocessed dataset is also on [OSF (sk4fr)](https://osf.io/sk4fr/).

```bash
scripts/download_data.sh   # -> data/compiled_fixations.csv, data/participant_info.csv
```

## Run it

```bash
uv run et-cs1 \
    --fixations data/compiled_fixations.csv \
    --participants data/participant_info.csv \
    --output-dir artifacts
```

Writes `artifacts/age_duration.pdf`, `artifacts/onset_duration.pdf`, and
`artifacts/results.json`. The full run over ~115k fixations (4,500+ participants)
takes a few seconds.

## Results on the current public data

**Task 2 reproduces the paper well.** Onset has a small but highly significant
positive linear effect on duration (`β₁ ≈ 0.0056`, `p < 0.001`); the quadratic
term is not significant (`β₂ ≈ -0.0001`, `p ≈ 0.52`) — i.e. duration increases
roughly linearly as the trial goes on. The early-vs-late phase difference is large
and significant, and the per-participant slopes split into two clusters (a majority
with an *increasing* trend and a minority with a *decreasing* trend) with **no
meaningful separation by gender or age** — matching the paper.

**Task 1 does *not* reproduce on today's data.** The original paper (Dec 2024, on
~7,250 participants) reported a significant U-shape: `β₂ = 0.008`, `p = 0.001`.
On the current public snapshot the data has grown to **9,405 participants**, and the
per-age mean durations are essentially flat, so the fitted quadratic coefficient is
`β₂ ≈ -2.3e-06`, `p ≈ 0.64` — i.e. no evidence of the U-shape. This is reported
rather than hidden: the original finding appears to have been sample-dependent and
does not hold once the dataset is updated. The age→duration code path is unchanged
and is exercised by tests on data where the U-shape is present.

### Robustness test (not reproduced here)

The paper's robustness section re-ran the group's Hessels fixation-classifier
preprocessing over a grid of hyper-parameters (`HESSELS_MIN_FIX`,
`HESSELS_LAMBDA`, `HESSELS_THR`) and checked the stability of the age/onset
coefficients. That pipeline lives in a separate, private repository and needs the
**raw** gaze traces (not the preprocessed fixations), so it is not part of this
repo. It is described in `paper.pdf` and left as a reference to the original group
code.

## Reproducibility & limitations

- Results depend on the exact public dataset snapshot; the data has changed between
  the original paper and now (see Task 1 above). Pin a `data/` snapshot if you need
  to reproduce a specific run.
- The quadratic age test uses per-age means, so ages with few participants are
  noisier; the analysis window is `8 < age < 60` as in the paper.
- Task 2 drops fixations starting in the last 2 s to remove the 10 s cutoff bias.
- Per-participant models are fit only where a participant has ≥ 3 fixations.

## Development

```bash
uv run ruff check .
uv run pytest -v
```

Tests run on a small **synthetic** NEMO-style dataset (a built-in U-shaped age
relationship and an onset increase), so they need no network access and no download
of the 16 MB file. CI runs lint and tests on each push and pull request.

## Notes on the refactor

The original single notebook became the package above. The private Hessels
preprocessing/robustness cells (which import a non-public `constants` /
`utils.dataloader_helpers` and need raw gaze data) were removed from the runnable
code and documented as non-reproducible here. The data-loading and cleaning steps
that were duplicated across notebook cells were consolidated into
`eye_tracking.data`.
