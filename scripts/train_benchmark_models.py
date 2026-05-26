#!/usr/bin/env python3
"""Train synthetic benchmark models for Assignment 2.

This file is deliberately standalone: all configuration is in the block below
and all helper functions live in this same script. You can run it directly:

    python scripts/train_benchmark_models.py

What this benchmark does
------------------------
The real 360 suspect-model labels are hidden, so we create a small local
benchmark where labels are known:

* positive / stolen calibration models are derived from the target model;
* negative / independent calibration models are trained from scratch.

The detector notebook then asks: "Can my features rank these known stolen
models above these known independent models at low false-positive rate?"

By default this script creates 7 positive variants and 5 negative models:

* positives: copy, noisy, pruned, quantized, head_finetune, full_finetune,
  distilled;
* negatives: 5 independently initialized ResNet-18 models trained on CIFAR-100.

If you want exactly 5 positive models, remove two entries from
SELECTED_POSITIVE_VARIANTS below.
"""

from __future__ import annotations

# Standard-library imports used for files, paths, reproducibility, and typing.
import csv  # Writes calibration_manifest.csv.
import json  # Reads target_model/train_main_idx.json.
import random  # Samples deterministic CIFAR-100 subsets for negative models.
from pathlib import Path  # Handles paths without hard-coded string joins.
from typing import Dict, List, Mapping, Sequence  # Makes function inputs/outputs easier to understand.

# ML imports. The assignment models are PyTorch ResNet-18 checkpoints saved as safetensors.
import torch  # Main tensor/training library.
import torch.nn as nn  # Used to modify ResNet layers.
import torch.nn.functional as F  # Loss functions: cross-entropy, KL-divergence, softmax.
from safetensors.torch import load_file, save_file  # Official task checkpoints use .safetensors.
from torch.utils.data import DataLoader, Subset  # Mini-batch loading and CIFAR subset selection.
from torchvision import datasets, transforms  # CIFAR-100 and image transforms.
from torchvision.models import resnet18  # Base architecture used by the official task template.


# =============================================================================
# Configuration: edit these variables instead of passing command-line arguments.
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # Folder: assignement 2/

# If ASSETS_DIR does not contain the HF task files and DOWNLOAD_ASSETS is True,
# the script downloads SprintML/tml26_task2 into ASSETS_DIR.
ASSETS_DIR = PROJECT_ROOT / "data" / "tml26_task2"  # Where the HF assignment files should live.
DOWNLOAD_ASSETS = False  # Set True if you want this script to download the HF repo.
HF_REPO_ID = "SprintML/tml26_task2"  # Official Hugging Face repository for the task.

DATA_ROOT = PROJECT_ROOT / "data" / "cifar100"  # Where torchvision stores/downloads CIFAR-100.
OUT_DIR = PROJECT_ROOT / "runs" / "benchmark"  # Where generated benchmark checkpoints are saved.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # Uses GPU automatically when available.

GLOBAL_SEED = 0  # Base seed for reproducible positive variants.
SKIP_EXISTING = True  # Reuse existing generated checkpoints instead of retraining/overwriting.

# Methodological benchmark choices.
N_NEGATIVE_SEEDS = 5  # Number of independent scratch models, i.e. known not-stolen negatives.
SELECTED_POSITIVE_VARIANTS = (
    "copy",  # Exact target copy; should be easiest stolen case.
    "noisy",  # Target weights with small Gaussian noise; simulates mild post-processing.
    "pruned",  # Target with smallest weights zeroed; simulates compression/pruning.
    "quantized",  # Target quantized/dequantized to 8-bit; simulates export/compression.
    "head_finetune",  # Only final classifier layer is fine-tuned from target.
    "full_finetune",  # Entire target model is fine-tuned with low learning rate.
    "distilled",  # Fresh model trained on target soft labels; hardest positive for weight features.
)

# Runtime/training choices. These are here so you can shorten a debug run.
NEGATIVE_EPOCHS = 30  # Training length for independent negative models.
FINETUNE_EPOCHS = 5  # Short target fine-tuning length; enough to move weights without destroying lineage.
DISTILL_EPOCHS = 30  # Longer because the distilled student starts from random weights.
NEGATIVE_SUBSET_SIZE = 20_000  # Data used to train each independent negative.
FINETUNE_SUBSET_SIZE = 10_000  # Target-training examples used for fine-tuning/distillation positives.
BATCH_SIZE = 256  # Runtime batch size; change for your GPU memory.
NUM_WORKERS = 2  # Runtime DataLoader workers; change for your machine.

# Target preprocessing from the assignment PDF.
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)  # Normalization mean from assignment PDF.
CIFAR100_STD = (0.2675, 0.2565, 0.2761)  # Normalization std from assignment PDF.


# =============================================================================
# Model and asset helpers.
# =============================================================================


# Function: locate the task assets, or download them if you explicitly enabled downloading.
def download_assets_if_needed() -> Path:
    """Download the official HF repository only when requested."""

    target_path = ASSETS_DIR / "target_model" / "weights.safetensors"  # File that proves assets exist.
    if target_path.exists():  # If the target checkpoint is already there, no download is needed.
        return ASSETS_DIR  # Return the local asset folder.
    if not DOWNLOAD_ASSETS:  # Avoid surprise network downloads unless you set DOWNLOAD_ASSETS=True.
        raise FileNotFoundError(
            f"Could not find {target_path}. Either download SprintML/tml26_task2 "
            "to ASSETS_DIR or set DOWNLOAD_ASSETS = True."
        )
    from huggingface_hub import snapshot_download  # Imported here so it is only required when downloading.

    return Path(snapshot_download(repo_id=HF_REPO_ID, local_dir=str(ASSETS_DIR)))  # Download HF repo.


# Function: build the exact model architecture used by the target and suspect checkpoints.
def make_model() -> nn.Module:
    """Create the exact CIFAR-style ResNet-18 used by the assignment."""

    model = resnet18(weights=None)  # Start from torchvision ResNet-18 without pretrained weights.
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)  # CIFAR-style 3x3 stem.
    model.maxpool = nn.Identity()  # CIFAR images are 32x32, so the ImageNet maxpool is removed.
    model.fc = nn.Linear(model.fc.in_features, 100)  # CIFAR-100 has 100 classes.
    return model  # Caller loads checkpoint weights into this shape.


# Function: path helper for the target model checkpoint.
def target_checkpoint_path(assets_dir: Path) -> Path:
    return assets_dir / "target_model" / "weights.safetensors"  # Official target checkpoint path.


# Function: path helper for the target training-index JSON.
def target_train_indices_path(assets_dir: Path) -> Path:
    return assets_dir / "target_model" / "train_main_idx.json"  # Provided target training subset indices.


# Function: read the CIFAR-100 indices used to train the target model.
def read_target_train_indices(assets_dir: Path) -> List[int]:
    with target_train_indices_path(assets_dir).open("r", encoding="utf-8") as f:  # Open JSON file.
        return [int(x) for x in json.load(f)]  # Convert indices to Python ints.


# Function: load any target/suspect/calibration checkpoint into the official model shape.
def load_model(checkpoint_path: Path, device: str, eval_mode: bool = True) -> nn.Module:
    """Load a safetensors checkpoint into the official architecture."""

    model = make_model()  # Create empty architecture first.
    state_dict = load_file(str(checkpoint_path), device="cpu")  # Load checkpoint tensors on CPU safely.
    model.load_state_dict(state_dict, strict=True)  # strict=True catches architecture/checkpoint mismatch.
    model.to(device)  # Move model to CPU/GPU chosen in config.
    if eval_mode:  # Inference/scoring should disable train-time layers like dropout.
        model.eval()
    return model  # Ready for inference or additional training.


# Function: clone a model's weights onto CPU before saving/modifying them.
def cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}  # Safe copy.


# Function: save raw state_dict tensors to .safetensors.
def save_state_dict(state_dict: Mapping[str, torch.Tensor], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output folder exists.
    safe_state = {key: value.detach().cpu() for key, value in state_dict.items()}  # safetensors expects tensors.
    save_file(safe_state, str(output_path))  # Write checkpoint.


# Function: save a full model by extracting its state_dict first.
def save_model(model: nn.Module, output_path: Path) -> None:
    save_state_dict(cpu_state_dict(model), output_path)  # Reuse state_dict saver.


# =============================================================================
# Data helpers.
# =============================================================================


# Function: build the training augmentation/preprocessing pipeline.
def train_transform() -> transforms.Compose:
    """A simple CIFAR-100 training transform close to the target recipe."""

    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),  # Target used random horizontal flips.
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),  # Approximate target crop recipe.
            transforms.ToTensor(),  # Convert PIL image to CHW float tensor in [0, 1].
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),  # Match assignment normalization.
        ]
    )


# Function: load CIFAR-100 training data with the benchmark transform.
def make_train_dataset():
    return datasets.CIFAR100(  # torchvision will download if DATA_ROOT does not contain CIFAR-100.
        root=str(DATA_ROOT),
        train=True,
        download=True,
        transform=train_transform(),
    )


# Function: wrap a dataset/subset in a DataLoader.
def make_loader(dataset, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,  # CIFAR-100 dataset or Subset.
        batch_size=BATCH_SIZE,  # Configured runtime batch size.
        shuffle=shuffle,  # True for training; False would be used for deterministic evaluation.
        num_workers=NUM_WORKERS,  # Parallel data loading workers.
        pin_memory=torch.cuda.is_available(),  # Speeds CPU-to-GPU transfer when using CUDA.
    )


# Function: choose a deterministic random subset for independent negative training.
def random_subset_indices(total_size: int, subset_size: int, seed: int) -> List[int]:
    rng = random.Random(seed)  # Local RNG avoids disturbing other random state too much.
    indices = list(range(total_size))  # All CIFAR-100 train indices.
    rng.shuffle(indices)  # Different seed -> different independent model data subset.
    return indices[: min(subset_size, total_size)]  # Clip if subset_size is larger than dataset.


# =============================================================================
# Synthetic positive variants.
# =============================================================================


# Function: make a target-derived checkpoint by slightly perturbing floating-point weights.
def add_weight_noise(
    state_dict: Mapping[str, torch.Tensor],
    noise_std_fraction: float = 0.01,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Create a post-processed target variant by adding small weight noise."""

    generator = torch.Generator().manual_seed(seed)  # Makes the noisy variant reproducible.
    out = {}  # New state_dict is built tensor by tensor.
    for key, value in state_dict.items():  # Iterate over parameters and buffers.
        value = value.detach().cpu()  # Work on CPU copies so the target model is not modified.
        if value.is_floating_point() and value.numel() > 1:  # Only perturb real-valued tensors.
            scale = value.std().clamp_min(1e-8) * noise_std_fraction  # Noise is relative to tensor scale.
            noise = torch.randn(value.shape, generator=generator, dtype=value.dtype) * scale  # Gaussian noise.
            out[key] = value + noise  # Store perturbed tensor.
        else:
            out[key] = value.clone()  # Keep integer/singleton buffers unchanged.
    return out  # This is still a stolen/derived model because it starts from the target weights.


# Function: make a target-derived checkpoint by pruning small-magnitude weights.
def magnitude_prune_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    fraction: float = 0.20,
) -> Dict[str, torch.Tensor]:
    """Zero the smallest-magnitude weights to simulate pruning."""

    tensors = [  # Collect candidate weights for a global pruning threshold.
        value.detach().cpu().abs().flatten()  # Magnitudes, flattened.
        for value in state_dict.values()  # Check every parameter/buffer.
        if value.is_floating_point() and value.ndim > 1  # Skip BatchNorm vectors/buffers for stability.
    ]
    threshold = torch.quantile(torch.cat(tensors), fraction) if tensors else torch.tensor(0.0)  # Prune cutoff.
    out = {}  # New pruned state_dict.
    for key, value in state_dict.items():  # Apply pruning tensor by tensor.
        value = value.detach().cpu()  # Work on CPU copy.
        if value.is_floating_point() and value.ndim > 1:  # Prune convolution/linear weights.
            out[key] = value * (value.abs() > threshold).to(value.dtype)  # Zero small weights.
        else:
            out[key] = value.clone()  # Leave buffers and 1D parameters unchanged.
    return out  # This simulates a compressed stolen model.


# Function: make a target-derived checkpoint by simulating 8-bit weight export.
def uniform_quantize_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    bits: int = 8,
) -> Dict[str, torch.Tensor]:
    """Quantize and dequantize tensors to simulate low-precision export."""

    levels = 2**bits - 1  # Number of discrete quantization intervals.
    out = {}  # New quantized/dequantized state_dict.
    for key, value in state_dict.items():  # Process each tensor independently.
        value = value.detach().cpu()  # Work on CPU copy.
        if value.is_floating_point() and value.numel() > 1:  # Only quantize real-valued tensors.
            lo, hi = value.min(), value.max()  # Per-tensor min/max range.
            if torch.isclose(lo, hi):  # Constant tensors cannot be scaled safely.
                out[key] = value.clone()  # Keep constant tensor unchanged.
            else:
                scale = (hi - lo) / levels  # Uniform quantization step size.
                out[key] = torch.round((value - lo) / scale) * scale + lo  # Quantize then dequantize.
        else:
            out[key] = value.clone()  # Keep non-floating tensors unchanged.
    return out  # This simulates a stolen model after low-precision conversion.


# Function: choose and save one of the cheap target-derived positive variants.
def save_cheap_positive_variant(
    target_model: nn.Module,
    variant: str,
    output_path: Path,
    seed: int,
) -> None:
    """Save target-derived positives that do not require training."""

    base = cpu_state_dict(target_model)  # Start from the true target weights.
    if variant == "copy":  # Direct theft case.
        state = base
    elif variant == "noisy":  # Mild post-processing case.
        state = add_weight_noise(base, noise_std_fraction=0.01, seed=seed)
    elif variant == "pruned":  # Compression/pruning case.
        state = magnitude_prune_state_dict(base, fraction=0.20)
    elif variant == "quantized":  # Low-precision export case.
        state = uniform_quantize_state_dict(base, bits=8)
    else:
        raise ValueError(f"Unsupported cheap positive variant: {variant}")
    save_state_dict(state, output_path)  # Write the generated positive checkpoint.


# =============================================================================
# Training helpers for fine-tuning, distillation, and independent negatives.
# =============================================================================


# Function: make model initialization and subset sampling reproducible.
def set_seed(seed: int) -> None:
    random.seed(seed)  # Controls Python random operations.
    torch.manual_seed(seed)  # Controls PyTorch CPU random operations.
    if torch.cuda.is_available():  # CUDA has a separate RNG state.
        torch.cuda.manual_seed_all(seed)  # Controls PyTorch GPU random operations.


# Function: freeze everything except the final classifier head.
def freeze_backbone_for_head_finetune(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():  # Visit each named model parameter.
        parameter.requires_grad = name.startswith("fc.")  # Only fc.* parameters will receive gradients.


# Function: train a model with ordinary supervised cross-entropy.
def train_cross_entropy(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float = 5e-4,
) -> nn.Module:
    """Train or fine-tune with standard classification loss."""

    model.to(device).train()  # Move to CPU/GPU and enable training mode.
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],  # Skip frozen params.
        lr=lr,  # Learning rate chosen by caller for scratch vs fine-tune.
        momentum=0.9,  # Matches the target-training optimizer style.
        weight_decay=weight_decay,  # Standard ResNet regularization.
    )
    for epoch in range(epochs):  # Repeat full passes over the chosen subset.
        running_loss = 0.0  # Tracks average loss for progress output.
        for images, labels in loader:  # Iterate mini-batches.
            images = images.to(device)  # Move images to CPU/GPU.
            labels = labels.to(device)  # Move labels to CPU/GPU.
            optimizer.zero_grad(set_to_none=True)  # Clear stale gradients.
            loss = F.cross_entropy(model(images), labels)  # Supervised classification loss.
            loss.backward()  # Compute gradients.
            optimizer.step()  # Update trainable parameters.
            running_loss += float(loss.item()) * images.shape[0]  # Sum loss over examples.
        print(f"  epoch {epoch + 1:03d}/{epochs:03d} loss={running_loss / len(loader.dataset):.4f}")
    model.eval()  # Switch to inference mode before saving/scoring.
    return model  # Return trained/fine-tuned model.


# Function: train a fresh student to imitate the target model's soft probabilities.
def train_distilled_student(
    teacher: nn.Module,
    loader: DataLoader,
    device: str,
    epochs: int,
    lr: float = 0.1,
    temperature: float = 4.0,
    hard_label_weight: float = 0.20,
) -> nn.Module:
    """Train a fresh student on target soft labels."""

    teacher.to(device).eval()  # Teacher is the target model; it is not updated.
    student = make_model().to(device).train()  # Student starts from random weights.
    optimizer = torch.optim.SGD(student.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)  # Train student.
    temperature_sq = temperature * temperature  # Standard distillation scaling factor.
    for epoch in range(epochs):  # Distillation needs multiple full passes.
        running_loss = 0.0  # Tracks average distillation loss.
        for images, labels in loader:  # Mini-batches from target-training subset.
            images = images.to(device)  # Move images to CPU/GPU.
            labels = labels.to(device)  # Move labels for optional hard-label loss.
            with torch.no_grad():  # No gradients for teacher inference.
                teacher_probs = F.softmax(teacher(images) / temperature, dim=1)  # Soft target distribution.
            student_logits = student(images)  # Student predictions.
            soft_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),  # Student soft distribution.
                teacher_probs,  # Teacher soft distribution.
                reduction="batchmean",  # KL averaged over batch.
            ) * temperature_sq  # Scale gradient magnitude after temperature.
            hard_loss = F.cross_entropy(student_logits, labels)  # Small anchor to true labels.
            loss = (1.0 - hard_label_weight) * soft_loss + hard_label_weight * hard_loss  # Mixed objective.
            optimizer.zero_grad(set_to_none=True)  # Clear gradients.
            loss.backward()  # Backpropagate student loss.
            optimizer.step()  # Update student weights.
            running_loss += float(loss.item()) * images.shape[0]  # Sum for progress output.
        print(f"  epoch {epoch + 1:03d}/{epochs:03d} distill_loss={running_loss / len(loader.dataset):.4f}")
    student.eval()  # Switch to inference mode before saving/scoring.
    return student  # This is a known stolen positive, but weight similarity may be low.


# =============================================================================
# Manifest and main routine.
# =============================================================================


# Function: create one row for calibration_manifest.csv.
def manifest_row(
    model_id: str,
    path: Path,
    label: int,
    attack_family: str,
    seed: int,
    role: str,
    notes: str,
) -> Dict[str, str | int]:
    return {
        "model_id": model_id,  # Human-readable checkpoint name.
        "path": str(path),  # Where the generated .safetensors file is stored.
        "label": int(label),  # 1 = known stolen/derived, 0 = known independent.
        "attack_family": attack_family,  # Variant type, useful for leave-one-family-out validation.
        "seed": int(seed),  # Seed used to generate/train this model.
        "role": role,  # Text role: known_stolen or known_independent.
        "notes": notes,  # Short explanation shown in the notebook.
    }


# Function: write all benchmark rows to the manifest used by the notebook.
def write_manifest(rows: Sequence[Dict[str, str | int]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure manifest folder exists.
    with output_path.open("w", newline="", encoding="utf-8") as handle:  # Open CSV for writing.
        writer = csv.DictWriter(
            handle,  # File handle.
            fieldnames=["model_id", "path", "label", "attack_family", "seed", "role", "notes"],  # CSV columns.
        )
        writer.writeheader()  # First row: column names.
        writer.writerows(rows)  # One row per generated benchmark model.


# Function: orchestrate the full benchmark generation process.
def main() -> None:
    set_seed(GLOBAL_SEED)  # Make positive variants reproducible.
    assets_dir = download_assets_if_needed()  # Locate/download target checkpoint and train indices.
    OUT_DIR.mkdir(parents=True, exist_ok=True)  # Create benchmark output folder.
    checkpoint_dir = OUT_DIR / "calibration_models"  # All generated .safetensors go here.
    checkpoint_dir.mkdir(parents=True, exist_ok=True)  # Ensure checkpoint folder exists.

    print("Benchmark configuration")
    print(f"  assets: {assets_dir}")
    print(f"  output: {OUT_DIR}")
    print(f"  device: {DEVICE}")
    print(f"  positives: {len(SELECTED_POSITIVE_VARIANTS)} variants -> {SELECTED_POSITIVE_VARIANTS}")
    print(f"  negatives: {N_NEGATIVE_SEEDS} scratch models")

    target_model = load_model(target_checkpoint_path(assets_dir), device=DEVICE, eval_mode=True)  # Victim model.
    rows: List[Dict[str, str | int]] = []  # Manifest rows are collected as models are created.

    cheap_variants = {"copy", "noisy", "pruned", "quantized"}  # Positives that only edit the state_dict.
    for variant in SELECTED_POSITIVE_VARIANTS:  # Generate each requested positive variant.
        if variant not in cheap_variants:  # Fine-tune/distill variants are handled later.
            continue
        output_path = checkpoint_dir / f"positive_{variant}_seed{GLOBAL_SEED}.safetensors"  # Save path.
        if not (SKIP_EXISTING and output_path.exists()):  # Avoid overwriting unless requested.
            print(f"Saving positive variant: {variant}")
            save_cheap_positive_variant(target_model, variant, output_path, GLOBAL_SEED)  # Write checkpoint.
        rows.append(
            manifest_row(
                model_id=f"positive_{variant}_seed{GLOBAL_SEED}",  # Unique model id in manifest.
                path=output_path,  # Saved checkpoint path.
                label=1,  # Positive = stolen/derived from target.
                attack_family=variant,  # Which synthetic attack generated it.
                seed=GLOBAL_SEED,  # Reproducibility seed.
                role="known_stolen",  # Human-readable role.
                notes="Target-derived positive that does not require training.",
            )
        )

    train_dataset = make_train_dataset()  # CIFAR-100 train split with augmentation.
    target_indices = read_target_train_indices(assets_dir)  # Exact target-training subset from assignment.
    finetune_subset = Subset(train_dataset, target_indices[:FINETUNE_SUBSET_SIZE])  # Data for target-derived training.
    finetune_loader = make_loader(finetune_subset, shuffle=True)  # Shuffled mini-batches for training.

    if "head_finetune" in SELECTED_POSITIVE_VARIANTS:  # Optional positive: only final layer changes.
        output_path = checkpoint_dir / f"positive_head_finetune_seed{GLOBAL_SEED}.safetensors"  # Save path.
        if not (SKIP_EXISTING and output_path.exists()):  # Reuse if checkpoint already exists.
            print("Training positive variant: head_finetune")
            model = load_model(target_checkpoint_path(assets_dir), device=DEVICE, eval_mode=False)  # Start from target.
            freeze_backbone_for_head_finetune(model)  # Only classifier head is trainable.
            train_cross_entropy(model, finetune_loader, DEVICE, FINETUNE_EPOCHS, lr=0.01)  # Fine-tune head.
            save_model(model, output_path)  # Save generated positive.
        rows.append(
            manifest_row(
                f"positive_head_finetune_seed{GLOBAL_SEED}",  # Unique model id.
                output_path,  # Saved checkpoint path.
                1,  # Positive label.
                "head_finetune",  # Attack family.
                GLOBAL_SEED,  # Seed.
                "known_stolen",  # Role.
                "Target checkpoint with frozen-backbone classifier-head fine-tune.",
            )
        )

    if "full_finetune" in SELECTED_POSITIVE_VARIANTS:  # Optional positive: all target weights can change.
        output_path = checkpoint_dir / f"positive_full_finetune_seed{GLOBAL_SEED}.safetensors"  # Save path.
        if not (SKIP_EXISTING and output_path.exists()):  # Reuse if checkpoint already exists.
            print("Training positive variant: full_finetune")
            model = load_model(target_checkpoint_path(assets_dir), device=DEVICE, eval_mode=False)  # Start from target.
            train_cross_entropy(model, finetune_loader, DEVICE, FINETUNE_EPOCHS, lr=0.001)  # Low LR preserves lineage.
            save_model(model, output_path)  # Save generated positive.
        rows.append(
            manifest_row(
                f"positive_full_finetune_seed{GLOBAL_SEED}",  # Unique model id.
                output_path,  # Saved checkpoint path.
                1,  # Positive label.
                "full_finetune",  # Attack family.
                GLOBAL_SEED,  # Seed.
                "known_stolen",  # Role.
                "Target checkpoint with low-LR full-model fine-tune.",
            )
        )

    if "distilled" in SELECTED_POSITIVE_VARIANTS:  # Optional positive: fresh student imitates target behavior.
        output_path = checkpoint_dir / f"positive_distilled_seed{GLOBAL_SEED}.safetensors"  # Save path.
        if not (SKIP_EXISTING and output_path.exists()):  # Reuse if checkpoint already exists.
            print("Training positive variant: distilled")
            teacher = load_model(target_checkpoint_path(assets_dir), device=DEVICE, eval_mode=True)  # Target teacher.
            student = train_distilled_student(
                teacher,  # Model being stolen by distillation.
                finetune_loader,  # Data used to query the teacher.
                DEVICE,  # CPU/GPU.
                DISTILL_EPOCHS,  # Student training length.
                lr=0.1,  # Scratch-style learning rate.
                temperature=4.0,  # Softens teacher probabilities.
                hard_label_weight=0.20,  # Keeps a small true-label component.
            )
            save_model(student, output_path)  # Save generated positive.
        rows.append(
            manifest_row(
                f"positive_distilled_seed{GLOBAL_SEED}",  # Unique model id.
                output_path,  # Saved checkpoint path.
                1,  # Positive label.
                "distilled",  # Attack family.
                GLOBAL_SEED,  # Seed.
                "known_stolen",  # Role.
                "Fresh student trained on target soft labels.",
            )
        )

    for offset in range(N_NEGATIVE_SEEDS):  # Generate independent not-stolen models.
        seed = GLOBAL_SEED + 1000 + offset  # Offset avoids colliding with positive seed.
        output_path = checkpoint_dir / f"negative_scratch_seed{seed}.safetensors"  # Save path.
        if not (SKIP_EXISTING and output_path.exists()):  # Reuse if checkpoint already exists.
            print(f"Training negative scratch model seed={seed}")
            set_seed(seed)  # Different initialization/subset for each negative model.
            subset_indices = random_subset_indices(len(train_dataset), NEGATIVE_SUBSET_SIZE, seed)  # Data subset.
            negative_loader = make_loader(Subset(train_dataset, subset_indices), shuffle=True)  # Train batches.
            model = make_model()  # Fresh random ResNet-18, not initialized from target.
            train_cross_entropy(model, negative_loader, DEVICE, NEGATIVE_EPOCHS, lr=0.1)  # Train from scratch.
            save_model(model, output_path)  # Save known independent negative.
        rows.append(
            manifest_row(
                f"negative_scratch_seed{seed}",  # Unique model id.
                output_path,  # Saved checkpoint path.
                0,  # Negative label = not stolen.
                "scratch_same_distribution",  # Hard negative family.
                seed,  # Seed.
                "known_independent",  # Role.
                "Independent ResNet-18 trained from scratch on CIFAR-100.",
            )
        )

    manifest_path = OUT_DIR / "calibration_manifest.csv"  # Notebook reads this manifest.
    write_manifest(rows, manifest_path)  # Save labels and checkpoint paths.
    print(f"Wrote {len(rows)} rows to {manifest_path}")


if __name__ == "__main__":
    main()  # Run the benchmark generator when this file is executed directly.
