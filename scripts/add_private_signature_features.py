#!/usr/bin/env python3
"""Add target-private functional signature features to cached feature tables.

This is a no-training improvement stage. It asks whether each suspect matches
the target especially well on the target's private training images from
`train_main_idx.json`, compared with fresh CIFAR-100 test images.

Inputs needed:
    data/tml26_task2/target_model/weights.safetensors
    data/tml26_task2/target_model/train_main_idx.json
    data/tml26_task2/suspect_models/*.safetensors
    runs/ensemble/suspect_features.csv

Optional richer input:
    runs/ensemble/suspect_features_plus_dataset.csv

Outputs:
    runs/ensemble/private_signature_features.csv
    runs/ensemble/suspect_features_plus_private.csv
    runs/ensemble/suspect_features_plus_dataset_private.csv  if GMM features exist

After this finishes, run:
    python scripts/make_submission.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset


# =============================================================================
# Configuration: edit paths/counts here.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "data" / "tml26_task2"
DATA_ROOT = PROJECT_ROOT / "data" / "cifar100"
RUN_DIR = PROJECT_ROOT / "runs" / "ensemble"
BENCHMARK_DIR = PROJECT_ROOT / "runs" / "benchmark"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DOWNLOAD_ASSETS = False
SUSPECT_LIMIT = None  # Set e.g. 30 for a smoke test; None scores all 360.
BATCH_SIZE = 512
NUM_WORKERS = 2

# Methodological knobs. Larger counts give stabler estimates but more inference.
N_PRIVATE_SIGNATURE = 5000  # Target-private train images from train_main_idx.json.
N_PUBLIC_SIGNATURE = 5000  # CIFAR-100 test images used as public reference.
RANDOM_SEED = 321  # Fixed split seed so reruns are comparable.


# =============================================================================
# Project imports.
# =============================================================================

sys.path.insert(0, str(PROJECT_ROOT))

from src.assets import (  # noqa: E402
    download_assets,
    load_model,
    read_train_indices,
    suspect_checkpoint_paths,
    target_checkpoint_path,
)
from src.data import cifar100_dataset, default_transform, make_loader  # noqa: E402
from src.features import collect_logits  # noqa: E402
from src.private_signature import private_signature_features_from_logits  # noqa: E402


def resolve_assets_dir() -> Path:
    """Return the asset directory, optionally downloading it."""

    if target_checkpoint_path(ASSETS_DIR).exists():
        return ASSETS_DIR
    if DOWNLOAD_ASSETS:
        return download_assets(ASSETS_DIR)
    raise FileNotFoundError(
        f"Missing assignment assets at {ASSETS_DIR}. Put SprintML/tml26_task2 "
        "there or set DOWNLOAD_ASSETS=True."
    )


def build_signature_loaders(assets_dir: Path):
    """Create private and public loaders for the target-signature comparison."""

    rng = np.random.default_rng(RANDOM_SEED)
    train_indices = np.array(read_train_indices(assets_dir), dtype=int)
    rng.shuffle(train_indices)
    private_indices = train_indices[: min(N_PRIVATE_SIGNATURE, len(train_indices))].tolist()

    train_ds = cifar100_dataset(DATA_ROOT, train=True, transform=default_transform(), download=True)
    test_ds = cifar100_dataset(DATA_ROOT, train=False, transform=default_transform(), download=True)
    public_count = min(N_PUBLIC_SIGNATURE, len(test_ds))
    public_indices = rng.choice(len(test_ds), size=public_count, replace=False).tolist()

    private_loader = make_loader(
        Subset(train_ds, private_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    public_loader = make_loader(
        Subset(test_ds, public_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    return private_loader, public_loader


def compute_one_model_features(
    checkpoint_path: Path,
    model_id: str,
    private_loader,
    public_loader,
    target_private_logits: torch.Tensor,
    private_labels: torch.Tensor,
    target_public_logits: torch.Tensor,
    public_labels: torch.Tensor,
) -> Dict[str, float | str]:
    """Load one model and compare it with the target on private/public data."""

    model = load_model(checkpoint_path, device=DEVICE, eval_mode=True)
    suspect_private_logits, _ = collect_logits(model, private_loader, DEVICE)
    suspect_public_logits, _ = collect_logits(model, public_loader, DEVICE)
    row = private_signature_features_from_logits(
        target_private_logits=target_private_logits,
        suspect_private_logits=suspect_private_logits,
        private_labels=private_labels,
        target_public_logits=target_public_logits,
        suspect_public_logits=suspect_public_logits,
        public_labels=public_labels,
    )
    row["model_id"] = model_id
    return row


def feature_input_path(base_path: Path, plus_dataset_path: Path) -> Path:
    """Use the GMM-augmented table as input when it already exists."""

    if plus_dataset_path.exists():
        return plus_dataset_path
    return base_path


def merge_features(base_path: Path, extra_df: pd.DataFrame, output_path: Path) -> None:
    """Merge private-signature columns into an existing feature CSV."""

    if not base_path.exists():
        return
    base = pd.read_csv(base_path)
    merged = base.merge(extra_df.drop(columns=["id"], errors="ignore"), on="model_id", how="left")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"wrote {output_path}")


def calibration_checkpoint_path(row) -> Path | None:
    """Resolve calibration checkpoints even if a manifest came from another machine."""

    manifest_path = Path(row.path)
    if manifest_path.exists():
        return manifest_path
    local_path = BENCHMARK_DIR / "calibration_models" / f"{row.model_id}.safetensors"
    if local_path.exists():
        return local_path
    return None


def main() -> None:
    """Compute private-signature features and merge them into cached tables."""

    assets_dir = resolve_assets_dir()
    private_loader, public_loader = build_signature_loaders(assets_dir)

    print("collecting target private/public logits once")
    target_model = load_model(target_checkpoint_path(assets_dir), device=DEVICE, eval_mode=True)
    target_private_logits, private_labels = collect_logits(target_model, private_loader, DEVICE)
    target_public_logits, public_labels = collect_logits(target_model, public_loader, DEVICE)

    rows: List[Dict[str, float | str | int]] = []
    suspect_paths = suspect_checkpoint_paths(assets_dir, limit=SUSPECT_LIMIT)
    for suspect_id, checkpoint_path in enumerate(suspect_paths):
        print(f"private-signature features for suspect {suspect_id:03d}")
        row = compute_one_model_features(
            checkpoint_path=checkpoint_path,
            model_id=f"suspect_{suspect_id:03d}",
            private_loader=private_loader,
            public_loader=public_loader,
            target_private_logits=target_private_logits,
            private_labels=private_labels,
            target_public_logits=target_public_logits,
            public_labels=public_labels,
        )
        row["id"] = suspect_id
        rows.append(row)

    suspect_extra = pd.DataFrame(rows)
    out_path = RUN_DIR / "private_signature_features.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suspect_extra.to_csv(out_path, index=False)
    print(f"wrote {out_path}")

    base_suspect_path = RUN_DIR / "suspect_features.csv"
    dataset_suspect_path = RUN_DIR / "suspect_features_plus_dataset.csv"
    merge_features(base_suspect_path, suspect_extra, RUN_DIR / "suspect_features_plus_private.csv")
    if dataset_suspect_path.exists():
        merge_features(
            dataset_suspect_path,
            suspect_extra,
            RUN_DIR / "suspect_features_plus_dataset_private.csv",
        )

    manifest_path = BENCHMARK_DIR / "calibration_manifest.csv"
    if manifest_path.exists():
        calibration_manifest = pd.read_csv(manifest_path)
        cal_rows = []
        for row in calibration_manifest.itertuples(index=False):
            checkpoint_path = calibration_checkpoint_path(row)
            if checkpoint_path is None:
                print(f"skipping missing calibration checkpoint for {row.model_id}")
                continue
            print(f"private-signature features for calibration {row.model_id}")
            features = compute_one_model_features(
                checkpoint_path=checkpoint_path,
                model_id=row.model_id,
                private_loader=private_loader,
                public_loader=public_loader,
                target_private_logits=target_private_logits,
                private_labels=private_labels,
                target_public_logits=target_public_logits,
                public_labels=public_labels,
            )
            cal_rows.append(features)
        if cal_rows:
            calibration_extra = pd.DataFrame(cal_rows)
            calibration_extra.to_csv(RUN_DIR / "calibration_private_signature_features.csv", index=False)
            print(f"wrote {RUN_DIR / 'calibration_private_signature_features.csv'}")

            base_calibration_path = RUN_DIR / "calibration_features.csv"
            dataset_calibration_path = RUN_DIR / "calibration_features_plus_dataset.csv"
            merge_features(
                base_calibration_path,
                calibration_extra,
                RUN_DIR / "calibration_features_plus_private.csv",
            )
            if dataset_calibration_path.exists():
                merge_features(
                    dataset_calibration_path,
                    calibration_extra,
                    RUN_DIR / "calibration_features_plus_dataset_private.csv",
                )


if __name__ == "__main__":
    main()
