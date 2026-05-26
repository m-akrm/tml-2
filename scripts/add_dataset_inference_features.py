#!/usr/bin/env python3
"""Add dataset-inference/GMM features to the cached feature tables.

This script is the fast alternative to training new models. It uses the paper's
core idea: a stolen/derived model may treat the target's private training images
slightly differently from fresh test images. We measure that with:

1. a one-GMM log-likelihood gap on logits;
2. simpler train-vs-test gaps in confidence, margin, entropy, and loss.

Inputs needed:
    data/tml26_task2/target_model/train_main_idx.json
    data/tml26_task2/suspect_models/*.safetensors
    runs/ensemble/suspect_features.csv

Outputs:
    runs/ensemble/dataset_inference_features.csv
    runs/ensemble/suspect_features_plus_dataset.csv
    runs/ensemble/suspect_features_plus_dataset_private.csv  if private features exist
    runs/ensemble/calibration_features_plus_dataset.csv   if calibration exists

After this finishes, run:
    python scripts/make_submission.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset


# =============================================================================
# Configuration: edit paths/counts here for the 5-hour hackathon window.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "data" / "tml26_task2"
DATA_ROOT = PROJECT_ROOT / "data" / "cifar100"
RUN_DIR = PROJECT_ROOT / "runs" / "ensemble"
BENCHMARK_DIR = PROJECT_ROOT / "runs" / "benchmark"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DOWNLOAD_ASSETS = False
SUSPECT_LIMIT = None  # Set e.g. 30 for a quick smoke test; None scores all 360.
BATCH_SIZE = 512
NUM_WORKERS = 2

# GMM/dataset-inference methodological knobs. These are not ordinary runtime
# settings: they control how strong and stable the new signal is.
N_GMM_FIT = 5000  # Target-private images used to fit the one-GMM logit density.
N_PRIVATE_EVAL = 5000  # Held-out target-private images used for the private score.
N_PUBLIC_EVAL = 5000  # CIFAR-100 test images used as the non-private reference.
N_COMPONENTS = 8  # More components can model logit clusters, but overfits faster.
N_EM_ITER = 35  # EM iterations for the diagonal GMM.
REG_COVAR = 1e-3  # Variance floor that keeps the GMM numerically stable.
RANDOM_SEED = 123  # Fixed split seed so reruns are comparable.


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
from src.data import cifar100_dataset, default_transform, make_loader
from src.dataset_inference import (  # noqa: E402
    DatasetInferenceConfig,
    collect_logits_and_stats,
    dataset_inference_features_from_stats,
)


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


def build_dataset_loaders(assets_dir: Path, config: DatasetInferenceConfig):
    """Create DP2, DP1, and DN loaders.

    DP2 fits the GMM, DP1 evaluates target-private behavior, and DN is fresh
    CIFAR-100 test data from the same distribution.
    """

    rng = np.random.default_rng(config.seed)
    train_indices = np.array(read_train_indices(assets_dir), dtype=int)
    rng.shuffle(train_indices)
    need = config.n_gmm_fit + config.n_private_eval
    if len(train_indices) < need:
        raise ValueError(f"Need at least {need} target training indices, got {len(train_indices)}")

    fit_indices = train_indices[: config.n_gmm_fit].tolist()
    private_indices = train_indices[config.n_gmm_fit : need].tolist()

    train_ds = cifar100_dataset(DATA_ROOT, train=True, transform=default_transform(), download=True)
    test_ds = cifar100_dataset(DATA_ROOT, train=False, transform=default_transform(), download=True)
    public_indices = rng.choice(len(test_ds), size=min(config.n_public_eval, len(test_ds)), replace=False).tolist()

    fit_loader = make_loader(
        Subset(train_ds, fit_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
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
    return fit_loader, private_loader, public_loader


def compute_one_model_features(
    checkpoint_path: Path,
    model_id: str,
    fit_loader,
    private_loader,
    public_loader,
    config: DatasetInferenceConfig,
    seed_offset: int,
) -> Dict[str, float | str | int]:
    """Load one model and compute dataset-inference features."""

    model = load_model(checkpoint_path, device=DEVICE, eval_mode=True)
    fit_stats = collect_logits_and_stats(model, fit_loader, DEVICE)
    private_stats = collect_logits_and_stats(model, private_loader, DEVICE)
    public_stats = collect_logits_and_stats(model, public_loader, DEVICE)
    row = dataset_inference_features_from_stats(
        fit_stats,
        private_stats,
        public_stats,
        config,
        seed_offset=seed_offset,
    )
    row["model_id"] = model_id
    return row


def merge_features(base_path: Path, extra_df: pd.DataFrame, output_path: Path) -> None:
    """Merge dataset-inference columns into an existing feature CSV."""

    if not base_path.exists():
        return
    base = pd.read_csv(base_path)
    merged = base.merge(extra_df, on="model_id", how="left")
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
    config = DatasetInferenceConfig(
        n_gmm_fit=N_GMM_FIT,
        n_private_eval=N_PRIVATE_EVAL,
        n_public_eval=N_PUBLIC_EVAL,
        n_components=N_COMPONENTS,
        n_em_iter=N_EM_ITER,
        reg_covar=REG_COVAR,
        seed=RANDOM_SEED,
    )
    assets_dir = resolve_assets_dir()
    fit_loader, private_loader, public_loader = build_dataset_loaders(assets_dir, config)

    rows: List[Dict[str, float | str | int]] = []
    suspect_paths = suspect_checkpoint_paths(assets_dir, limit=SUSPECT_LIMIT)
    for suspect_id, checkpoint_path in enumerate(suspect_paths):
        print(f"dataset-inference features for suspect {suspect_id:03d}")
        row = compute_one_model_features(
            checkpoint_path,
            model_id=f"suspect_{suspect_id:03d}",
            fit_loader=fit_loader,
            private_loader=private_loader,
            public_loader=public_loader,
            config=config,
            seed_offset=suspect_id,
        )
        row["id"] = suspect_id
        rows.append(row)

    suspect_extra = pd.DataFrame(rows)
    out_path = RUN_DIR / "dataset_inference_features.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suspect_extra.to_csv(out_path, index=False)
    print(f"wrote {out_path}")
    merge_features(
        RUN_DIR / "suspect_features.csv",
        suspect_extra.drop(columns=["id"], errors="ignore"),
        RUN_DIR / "suspect_features_plus_dataset.csv",
    )
    if (RUN_DIR / "suspect_features_plus_private.csv").exists():
        merge_features(
            RUN_DIR / "suspect_features_plus_private.csv",
            suspect_extra.drop(columns=["id"], errors="ignore"),
            RUN_DIR / "suspect_features_plus_dataset_private.csv",
        )

    manifest_path = BENCHMARK_DIR / "calibration_manifest.csv"
    if manifest_path.exists():
        calibration_manifest = pd.read_csv(manifest_path)
        cal_rows = []
        for offset, row in enumerate(calibration_manifest.itertuples(index=False)):
            checkpoint_path = calibration_checkpoint_path(row)
            if checkpoint_path is None:
                print(f"skipping missing calibration checkpoint for {row.model_id}")
                continue
            print(f"dataset-inference features for calibration {row.model_id}")
            features = compute_one_model_features(
                checkpoint_path,
                model_id=row.model_id,
                fit_loader=fit_loader,
                private_loader=private_loader,
                public_loader=public_loader,
                config=config,
                seed_offset=10_000 + offset,
            )
            cal_rows.append(features)
        if cal_rows:
            calibration_extra = pd.DataFrame(cal_rows)
            calibration_extra.to_csv(RUN_DIR / "calibration_dataset_inference_features.csv", index=False)
            print(f"wrote {RUN_DIR / 'calibration_dataset_inference_features.csv'}")
            merge_features(
                RUN_DIR / "calibration_features.csv",
                calibration_extra,
                RUN_DIR / "calibration_features_plus_dataset.csv",
            )
            if (RUN_DIR / "calibration_features_plus_private.csv").exists():
                merge_features(
                    RUN_DIR / "calibration_features_plus_private.csv",
                    calibration_extra,
                    RUN_DIR / "calibration_features_plus_dataset_private.csv",
                )


if __name__ == "__main__":
    main()
