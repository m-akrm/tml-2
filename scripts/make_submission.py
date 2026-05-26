#!/usr/bin/env python3
"""Produce the final recommended `submission.csv`.

This is the script to cite in the README/report when explaining how the final
CSV was produced. It assumes the expensive notebook stage has already generated:

    runs/ensemble/suspect_features.csv
    runs/ensemble/calibration_features.csv

If `scripts/add_dataset_inference_features.py` has also been run, this script
automatically prefers:

    runs/ensemble/suspect_features_plus_dataset.csv
    runs/ensemble/calibration_features_plus_dataset.csv

If `scripts/add_private_signature_features.py` has also been run, it prefers
the private-signature enriched table, with or without GMM features.

It then applies the recommended `precision_tiered` score and writes:

    runs/ensemble/submission.csv

Run from the project folder:

    python scripts/make_submission.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "runs" / "ensemble"
SUSPECT_FEATURES_PATH = RUN_DIR / "suspect_features.csv"
CALIBRATION_FEATURES_PATH = RUN_DIR / "calibration_features.csv"
SUSPECT_FEATURES_PLUS_DATASET_PATH = RUN_DIR / "suspect_features_plus_dataset.csv"
CALIBRATION_FEATURES_PLUS_DATASET_PATH = RUN_DIR / "calibration_features_plus_dataset.csv"
SUSPECT_FEATURES_PLUS_PRIVATE_PATH = RUN_DIR / "suspect_features_plus_private.csv"
CALIBRATION_FEATURES_PLUS_PRIVATE_PATH = RUN_DIR / "calibration_features_plus_private.csv"
SUSPECT_FEATURES_PLUS_DATASET_PRIVATE_PATH = RUN_DIR / "suspect_features_plus_dataset_private.csv"
CALIBRATION_FEATURES_PLUS_DATASET_PRIVATE_PATH = RUN_DIR / "calibration_features_plus_dataset_private.csv"
SUBMISSION_PATH = RUN_DIR / "submission.csv"
DIAGNOSTIC_PATH = RUN_DIR / "score_diagnostics_sorted.csv"

sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DetectorConfig  # noqa: E402
from src.scoring import (  # noqa: E402
    build_family_scores,
    raw_signal_score_variants,
    tune_family_weights_leave_one_family_out,
)
from src.validation import write_submission  # noqa: E402


def preferred_feature_path(paths: list[Path]) -> Path:
    """Return the richest generated feature table from a priority list."""

    for path in paths:
        if path.exists():
            return path
    return paths[-1]


def main() -> None:
    """Read cached feature tables, compute `precision_tiered`, and write CSV."""

    config = DetectorConfig()
    suspect_features_path = preferred_feature_path(
        [
            SUSPECT_FEATURES_PLUS_DATASET_PRIVATE_PATH,
            SUSPECT_FEATURES_PLUS_PRIVATE_PATH,
            SUSPECT_FEATURES_PLUS_DATASET_PATH,
            SUSPECT_FEATURES_PATH,
        ]
    )
    calibration_features_path = preferred_feature_path(
        [
            CALIBRATION_FEATURES_PLUS_DATASET_PRIVATE_PATH,
            CALIBRATION_FEATURES_PLUS_PRIVATE_PATH,
            CALIBRATION_FEATURES_PLUS_DATASET_PATH,
            CALIBRATION_FEATURES_PATH,
        ]
    )

    if not suspect_features_path.exists():
        raise FileNotFoundError(
            f"Missing {SUSPECT_FEATURES_PATH}. Run ensemble_detector.ipynb first "
            "until it creates suspect_features.csv. For the optional GMM stage, "
            "run scripts/add_dataset_inference_features.py after that. For the "
            "optional private-signature stage, run "
            "scripts/add_private_signature_features.py."
        )

    print(f"Using suspect features: {suspect_features_path}")
    suspect_features = pd.read_csv(suspect_features_path)
    calibration_features = None
    weights = config.weights()
    if calibration_features_path.exists():
        print(f"Using calibration features: {calibration_features_path}")
        calibration_features = pd.read_csv(calibration_features_path)
        calibration_family_scores = build_family_scores(
            calibration_features,
            calibration_df=calibration_features,
        )
        weights = tune_family_weights_leave_one_family_out(
            calibration_features,
            calibration_family_scores,
            step=config.ensemble_weight_grid,
        )

    family_scores = build_family_scores(suspect_features, calibration_df=calibration_features)
    raw_variants = raw_signal_score_variants(
        suspect_features,
        family_scores=family_scores,
        weights=weights,
        smoothing_alpha=config.score_smoothing_alpha,
    )
    scores = raw_variants["precision_tiered"]
    submission = write_submission(suspect_features["id"].astype(int), scores.astype(float), SUBMISSION_PATH)

    diagnostic = suspect_features[["id"]].copy()
    for col in family_scores.columns:
        diagnostic[col] = family_scores[col]
    for col in raw_variants.columns:
        diagnostic[col] = raw_variants[col]
    diagnostic.sort_values("precision_tiered", ascending=False).to_csv(DIAGNOSTIC_PATH, index=False)

    print(f"Wrote {SUBMISSION_PATH}")
    print(f"Wrote {DIAGNOSTIC_PATH}")
    print(submission["score"].describe().to_string())


if __name__ == "__main__":
    main()
