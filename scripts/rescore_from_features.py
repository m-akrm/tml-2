#!/usr/bin/env python3
"""Create improved submission CSVs from an existing suspect_features.csv.

Use this after the notebook has already computed model features. It is cheap:
it does not load PyTorch models, does not regenerate fingerprints, and does not
recompute logits/CKA. If dataset-inference or private-signature features exist,
it uses those too. Otherwise it only changes the way feature families are
combined.

Run:

    python scripts/rescore_from_features.py

Then inspect the generated CSVs in `runs/ensemble/rescore_variants/`.
The recommended first retry is `submission_precision_tiered.csv`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


# =============================================================================
# Configuration: edit paths here if your feature files live somewhere else.
# =============================================================================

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
OUTPUT_DIR = RUN_DIR / "rescore_variants"


# =============================================================================
# Import project scoring helpers.
# =============================================================================

sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DetectorConfig  # noqa: E402
from src.scoring import (  # noqa: E402
    ablation_table,
    build_family_scores,
    ensemble_score_variants,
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
            f"Missing {SUSPECT_FEATURES_PATH}. Run the detector notebook until "
            "it writes suspect_features.csv, or update SUSPECT_FEATURES_PATH."
        )

    print(f"Using suspect features: {suspect_features_path}")
    suspect_features = pd.read_csv(suspect_features_path)
    calibration_features = None
    if calibration_features_path.exists():
        print(f"Using calibration features: {calibration_features_path}")
        calibration_features = pd.read_csv(calibration_features_path)

    family_scores = build_family_scores(suspect_features, calibration_df=calibration_features)
    if calibration_features is not None and len(calibration_features):
        calibration_family_scores = build_family_scores(calibration_features, calibration_df=calibration_features)
        weights = tune_family_weights_leave_one_family_out(
            calibration_features,
            calibration_family_scores,
            step=config.ensemble_weight_grid,
        )
        print("Calibration ablation:")
        print(ablation_table(calibration_features, calibration_family_scores, weights).to_string(index=False))
    else:
        weights = config.weights()
        print("No calibration_features.csv found; using prior weights.")

    print("Weights used:", weights)
    variants = ensemble_score_variants(
        family_scores,
        weights=weights,
        smoothing_alpha=config.score_smoothing_alpha,
    )
    raw_variants = raw_signal_score_variants(
        suspect_features,
        family_scores=family_scores,
        weights=weights,
        smoothing_alpha=config.score_smoothing_alpha,
    )
    variants = pd.concat([variants, raw_variants], axis=1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for method in variants.columns:
        output_path = OUTPUT_DIR / f"submission_{method}.csv"
        write_submission(suspect_features["id"].astype(int), variants[method].astype(float), output_path)
        print(f"wrote {output_path}")

    diagnostic = suspect_features[["id"]].copy()
    for col in family_scores.columns:
        diagnostic[col] = family_scores[col]
    for col in variants.columns:
        diagnostic[col] = variants[col]
    diagnostic.sort_values("precision_tiered", ascending=False).to_csv(
        OUTPUT_DIR / "score_diagnostics_sorted.csv",
        index=False,
    )
    print(f"wrote {OUTPUT_DIR / 'score_diagnostics_sorted.csv'}")


if __name__ == "__main__":
    main()
