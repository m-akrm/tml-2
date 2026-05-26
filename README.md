# Assignment 2: Ensemble Stolen-Model Detector

This folder contains a documented implementation scaffold for the model-stealing detection assignment. It uses the official Hugging Face task assets from `SprintML/tml26_task2` and produces a continuous `submission.csv` for the 360 suspect models.

## Contents

- `scripts/train_benchmark_models.py` creates a local synthetic benchmark with known stolen and known independent models.
- `scripts/add_dataset_inference_features.py` adds a no-training GMM/dataset-inference signal inspired by the shared paper.
- `scripts/add_private_signature_features.py` adds a no-training target-private functional signature signal.
- `notebooks/ensemble_detector.ipynb` interactively generates AnaFP-style fingerprints, extracts features, validates locally, scores suspects, and writes `submission.csv`.
- `src/` contains reusable helpers for asset loading, CIFAR-100 data, feature extraction, fingerprinting, scoring, training, and validation.

## Expected Assets

The code expects the Hugging Face repository layout:

```text
target_model/weights.safetensors
target_model/train_main_idx.json
suspect_models/suspect_000.safetensors
...
suspect_models/suspect_359.safetensors
```

The notebook can download this repository if you set `DOWNLOAD_ASSETS = True`, or you can download it manually and point `ASSETS_DIR` to it.

## Run the Calibration Benchmark

Run this separately from the notebook because it trains models. Edit the
configuration block at the top of the script first, especially `ASSETS_DIR`,
`DATA_ROOT`, `OUT_DIR`, `DEVICE`, `N_NEGATIVE_SEEDS`, and
`SELECTED_POSITIVE_VARIANTS`.

```bash
cd "assignement 2"
python scripts/train_benchmark_models.py
```

The script writes:

```text
runs/benchmark/calibration_models/*.safetensors
runs/benchmark/calibration_manifest.csv
```

These files give the notebook known positives and negatives for proxy validation. Do not include large generated checkpoints in the final CMS zip unless required.

By default the script creates 7 positive models and 5 negative models:

- positives: target copy, noisy target, pruned target, quantized target, head fine-tune, full fine-tune, and distilled student;
- negatives: five independently initialized ResNet-18 models trained from scratch on CIFAR-100.

To make exactly 5 positives, remove two entries from `SELECTED_POSITIVE_VARIANTS`.

## Run the Detector Notebook

Open:

```text
notebooks/ensemble_detector.ipynb
```

Then run the cells in order:

1. configure paths and device;
2. load assignment assets and CIFAR-100 probes;
3. load the calibration manifest;
4. generate or load AnaFP-style fingerprints;
5. extract calibration features and validate `TPR@5%FPR`;
6. score the 360 suspect models;
7. write `runs/ensemble/submission.csv`.

For the final reproducible CSV, run:

```bash
python scripts/make_submission.py
```

This reads the cached feature tables from the notebook and writes
`runs/ensemble/submission.csv` using the recommended `precision_tiered` score.

For the extra no-training improvement path, run the GMM/dataset-inference stage
and private-signature stage between the notebook and final submission:

```bash
python scripts/add_dataset_inference_features.py
python scripts/add_private_signature_features.py
python scripts/make_submission.py
```

Both no-training scripts need the Hugging Face assets under `data/tml26_task2`
and CIFAR-100 under `data/cifar100`. They write richer feature tables such as
`runs/ensemble/suspect_features_plus_dataset_private.csv`.
`make_submission.py` automatically uses the richest table when it exists, so
the final CSV is still produced by the same reproducible command.

Expensive outputs are cached in `runs/ensemble/`. Set the notebook flags such as `REGENERATE_FINGERPRINTS`, `RESCORE_CALIBRATION`, and `RESCORE_SUSPECTS` when you want to recompute a stage.

If you already have `runs/ensemble/suspect_features.csv`, you can rescore
without recomputing model features:

```bash
python scripts/rescore_from_features.py
```

This writes multiple candidate CSVs to `runs/ensemble/rescore_variants/`.
The first retry I would submit is `submission_precision_tiered.csv`, because it
prioritizes exact/function-preserving behavior and clear weight lineage. The
next fallbacks to try are `submission_hybrid_mean_top2.csv` and
`submission_strict_intersection.csv`.

## Method Summary

The detector combines six evidence families:

- weight similarity for direct copies and light post-processing;
- representation CKA for inherited hidden features;
- functional/logit similarity on clean and OOD probes;
- AnaFP-style fingerprints that test target-specific decision-boundary behavior.
- target-private functional signatures that compare target/suspect behavior on
  `train_main_idx.json` images versus public CIFAR-100 test images.
- dataset-inference/GMM features that compare model behavior on the target
  private training indices versus fresh CIFAR-100 test images.

The default notebook score is now `precision_tiered`: it separately scores
exact/function-preserving behavior, weight lineage, fingerprint evidence,
functional agreement, private-signature evidence, and dataset-inference
evidence, then takes the strongest mechanism with a small hybrid ensemble
tie-breaker. With the default tiny
calibration benchmark, the code intentionally uses prior weights instead of
overfitting weights to five negatives:

```text
fingerprint 0.28
functional 0.22
private_signature 0.18
dataset 0.15
representation 0.10
weight 0.07
```

The most important validation is false-positive control on independently trained hard negatives, because the assignment says models trained from scratch on the same data distribution are not stolen.
