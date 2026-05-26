"""Assignment asset and model-loading helpers.

The official task template defines a CIFAR-style ResNet-18:
`3x3 conv1`, no initial maxpool, and a 100-class final layer. All detectors and
benchmark models should use this exact shape unless intentionally testing an
architecture-transfer/distillation case.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torchvision.models import resnet18

from .config import N_SUSPECTS, REPO_ID


def download_assets(local_dir: str | Path | None = None, repo_id: str = REPO_ID) -> Path:
    """Download or locate the Hugging Face assignment repository.

    Parameters
    ----------
    local_dir:
        Optional target directory. If omitted, Hugging Face's default cache is
        used. The returned path contains `target_model/` and `suspect_models/`.
    repo_id:
        Hugging Face repository id. Defaults to the official task repository.
    """

    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=repo_id, local_dir=str(local_dir) if local_dir else None)
    return Path(path)


def make_model(num_classes: int = 100) -> nn.Module:
    """Create the exact CIFAR-style ResNet-18 used by the assignment."""

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_state_dict(path: str | Path, device: str | torch.device = "cpu") -> dict:
    """Load a safetensors checkpoint as a plain PyTorch state dict."""

    return load_file(str(path), device=str(device))


def save_state_dict(state_dict: dict, path: str | Path) -> None:
    """Save a state dict in safetensors format, creating parent directories."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in state_dict.items()}
    save_file(cpu_state, str(path))


def load_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    strict: bool = True,
    eval_mode: bool = True,
) -> nn.Module:
    """Load one assignment model checkpoint into the official architecture."""

    model = make_model()
    state = load_state_dict(checkpoint_path, device="cpu")
    model.load_state_dict(state, strict=strict)
    model.to(device)
    if eval_mode:
        model.eval()
    return model


def target_checkpoint_path(assets_dir: str | Path) -> Path:
    """Return the target checkpoint path inside an assignment asset directory."""

    return Path(assets_dir) / "target_model" / "weights.safetensors"


def train_indices_path(assets_dir: str | Path) -> Path:
    """Return the provided target-training index JSON path."""

    return Path(assets_dir) / "target_model" / "train_main_idx.json"


def read_train_indices(assets_dir: str | Path) -> List[int]:
    """Read the provided CIFAR-100 training indices used for the target model."""

    with train_indices_path(assets_dir).open("r", encoding="utf-8") as f:
        return list(map(int, json.load(f)))


def suspect_checkpoint_path(assets_dir: str | Path, suspect_id: int) -> Path:
    """Return the safetensors path for one suspect id."""

    if suspect_id < 0 or suspect_id >= N_SUSPECTS:
        raise ValueError(f"suspect_id must be in [0, {N_SUSPECTS - 1}], got {suspect_id}")
    return Path(assets_dir) / "suspect_models" / f"suspect_{suspect_id:03d}.safetensors"


def suspect_checkpoint_paths(assets_dir: str | Path, limit: Optional[int] = None) -> List[Path]:
    """Return ordered suspect checkpoint paths."""

    n = N_SUSPECTS if limit is None else min(limit, N_SUSPECTS)
    return [suspect_checkpoint_path(assets_dir, i) for i in range(n)]


def iter_checkpoint_paths(paths: Iterable[str | Path]) -> Iterable[Path]:
    """Yield normalized checkpoint paths from any iterable of path-like values."""

    for path in paths:
        yield Path(path)
