"""Validation helpers for calibration results and final submissions."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import N_SUSPECTS


def validate_submission_frame(df: pd.DataFrame, n_suspects: int = N_SUSPECTS) -> None:
    """Raise a clear error if a submission frame violates task requirements."""

    if set(df.columns) != {"id", "score"}:
        raise ValueError("Submission must contain exactly the columns: id, score")
    if len(df) != n_suspects:
        raise ValueError(f"Submission must contain exactly {n_suspects} rows, got {len(df)}")
    ids = pd.to_numeric(df["id"], errors="raise").astype(int)
    expected = set(range(n_suspects))
    actual = set(ids.tolist())
    if actual != expected:
        missing = sorted(expected - actual)[:10]
        extra = sorted(actual - expected)[:10]
        raise ValueError(f"Submission ids must be 0..{n_suspects - 1}; missing={missing}, extra={extra}")
    if ids.duplicated().any():
        raise ValueError("Submission contains duplicated ids")
    scores = pd.to_numeric(df["score"], errors="raise").astype(float)
    if not np.isfinite(scores).all():
        raise ValueError("Submission scores must be finite numeric values")
    if scores.nunique() <= 2:
        raise ValueError("Scores look binary-only; submit continuous confidence scores")


def write_submission(ids: Iterable[int], scores: Iterable[float], output_path: str | Path) -> pd.DataFrame:
    """Create, validate, and write a task submission CSV."""

    df = pd.DataFrame({"id": list(ids), "score": list(scores)})
    validate_submission_frame(df)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values("id").to_csv(output_path, index=False)
    return df


def validate_calibration_manifest(df: pd.DataFrame) -> None:
    """Check the manifest emitted by the benchmark-generation script."""

    required = {"model_id", "path", "label", "attack_family", "seed", "role"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Calibration manifest missing columns: {sorted(missing)}")
    if not set(df["label"].astype(int)).issubset({0, 1}):
        raise ValueError("Calibration labels must be 0/1")
