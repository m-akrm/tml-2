"""Training and synthetic-variant helpers for the local calibration benchmark."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .assets import make_model, save_state_dict


def set_seed(seed: int) -> None:
    """Set common RNGs so calibration models are reproducible."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Return a detached CPU copy of a model state dict."""

    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def add_weight_noise(
    state_dict: Mapping[str, torch.Tensor],
    noise_std_fraction: float = 0.01,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Add small Gaussian noise to floating-point tensors.

    `noise_std_fraction` is relative to each tensor's own standard deviation,
    so it creates a mild post-processing variant rather than destroying the
    target model.
    """

    generator = torch.Generator().manual_seed(seed)
    out: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        value = value.detach().cpu()
        if value.is_floating_point() and value.numel() > 1:
            scale = value.std().clamp_min(1e-8) * noise_std_fraction
            noise = torch.randn(value.shape, generator=generator, dtype=value.dtype) * scale
            out[key] = value + noise
        else:
            out[key] = value.clone()
    return out


def magnitude_prune_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    fraction: float = 0.20,
) -> Dict[str, torch.Tensor]:
    """Zero the smallest-magnitude weights globally.

    Buffers and 1D tensors are left untouched because pruning BatchNorm scales
    can create unstable synthetic positives.
    """

    tensors = [
        v.detach().cpu().abs().flatten()
        for v in state_dict.values()
        if v.is_floating_point() and v.ndim > 1
    ]
    threshold = torch.quantile(torch.cat(tensors), fraction) if tensors else torch.tensor(0.0)
    out: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        value = value.detach().cpu()
        if value.is_floating_point() and value.ndim > 1:
            out[key] = value * (value.abs() > threshold).to(value.dtype)
        else:
            out[key] = value.clone()
    return out


def uniform_quantize_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    bits: int = 8,
) -> Dict[str, torch.Tensor]:
    """Quantize/dequantize floating tensors to simulate low-precision export."""

    levels = 2**bits - 1
    out: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        value = value.detach().cpu()
        if value.is_floating_point() and value.numel() > 1:
            lo, hi = value.min(), value.max()
            if torch.isclose(lo, hi):
                out[key] = value.clone()
            else:
                scale = (hi - lo) / levels
                out[key] = torch.round((value - lo) / scale) * scale + lo
        else:
            out[key] = value.clone()
    return out


def freeze_backbone_for_head_finetune(model: torch.nn.Module) -> None:
    """Freeze all parameters except the classifier head."""

    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")


def train_cross_entropy(
    model: torch.nn.Module,
    train_loader,
    device: str | torch.device,
    epochs: int,
    lr: float,
    weight_decay: float = 5e-4,
) -> torch.nn.Module:
    """Fine-tune or train a classifier with cross-entropy."""

    model.to(device)
    model.train()
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        momentum=0.9,
        weight_decay=weight_decay,
    )
    for _ in range(epochs):
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def train_distilled_student(
    teacher: torch.nn.Module,
    train_loader,
    device: str | torch.device,
    epochs: int,
    lr: float,
    temperature: float = 4.0,
    hard_label_weight: float = 0.20,
) -> torch.nn.Module:
    """Train a fresh ResNet-18 student on target-model soft labels."""

    teacher.to(device).eval()
    student = make_model().to(device).train()
    optimizer = torch.optim.SGD(student.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    t2 = temperature * temperature
    for _ in range(epochs):
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images)
                teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
            student_logits = student(images)
            soft_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                teacher_probs,
                reduction="batchmean",
            ) * t2
            hard_loss = F.cross_entropy(student_logits, labels)
            loss = (1.0 - hard_label_weight) * soft_loss + hard_label_weight * hard_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    student.eval()
    return student


@torch.no_grad()
def evaluate_accuracy(model: torch.nn.Module, loader, device: str | torch.device) -> float:
    """Compute top-1 accuracy for a sanity check."""

    model.to(device).eval()
    correct = 0
    total = 0
    for images, labels in loader:
        logits = model(images.to(device))
        correct += int((logits.argmax(1).cpu() == labels).sum().item())
        total += int(labels.numel())
    return correct / max(total, 1)


def save_model_variant(model: torch.nn.Module, output_path: str | Path) -> None:
    """Save a model variant as safetensors."""

    save_state_dict(clone_state_dict(model), output_path)


def materialize_state_variant(
    base_model: torch.nn.Module,
    output_path: str | Path,
    transform_name: str,
    seed: int = 0,
) -> None:
    """Create and save a cheap state-dict-only synthetic positive."""

    base = clone_state_dict(base_model)
    if transform_name == "copy":
        state = base
    elif transform_name == "noisy":
        state = add_weight_noise(base, noise_std_fraction=0.01, seed=seed)
    elif transform_name == "pruned":
        state = magnitude_prune_state_dict(base, fraction=0.20)
    elif transform_name == "quantized":
        state = uniform_quantize_state_dict(base, bits=8)
    else:
        raise ValueError(f"Unknown state transform: {transform_name}")
    save_state_dict(state, output_path)
