"""CIFAR-100 data helpers for probes, benchmark training, and anchors."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import CIFAR100_MEAN, CIFAR100_STD


def default_transform() -> transforms.Compose:
    """Return the official evaluation transform from the assignment PDF."""

    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def weak_train_transform() -> transforms.Compose:
    """Return a simple training transform matching the target recipe closely."""

    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def cifar100_dataset(
    root: str | Path,
    train: bool,
    transform=None,
    download: bool = True,
) -> datasets.CIFAR100:
    """Create a CIFAR-100 dataset with the provided transform."""

    return datasets.CIFAR100(
        root=str(root),
        train=train,
        download=download,
        transform=transform or default_transform(),
    )


def subset_from_indices(dataset: Dataset, indices: Sequence[int]) -> Subset:
    """Create a deterministic subset from explicit indices."""

    return Subset(dataset, list(map(int, indices)))


def random_subset_indices(
    total_size: int,
    subset_size: int,
    seed: int,
    avoid: Optional[Iterable[int]] = None,
) -> List[int]:
    """Sample deterministic subset indices, optionally avoiding known indices."""

    avoid_set = set(map(int, avoid or []))
    candidates = [i for i in range(total_size) if i not in avoid_set]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[: min(subset_size, len(candidates))]


def class_balanced_indices(
    dataset: Dataset,
    per_class: int,
    seed: int = 0,
    candidate_indices: Optional[Sequence[int]] = None,
) -> List[int]:
    """Return up to `per_class` examples per class from a CIFAR-like dataset.

    This helper assumes labels are available through `dataset.targets` for a raw
    CIFAR dataset. For `Subset`, pass indices against the underlying dataset.
    """

    if not hasattr(dataset, "targets"):
        raise TypeError("class_balanced_indices expects a dataset with a .targets attribute")

    rng = random.Random(seed)
    buckets: dict[int, list[int]] = defaultdict(list)
    indices = list(candidate_indices) if candidate_indices is not None else list(range(len(dataset)))
    for idx in indices:
        buckets[int(dataset.targets[int(idx)])].append(int(idx))

    selected: list[int] = []
    for cls in sorted(buckets):
        rng.shuffle(buckets[cls])
        selected.extend(buckets[cls][:per_class])
    rng.shuffle(selected)
    return selected


def make_loader(
    dataset: Dataset,
    batch_size: int = 256,
    shuffle: bool = False,
    num_workers: int = 2,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Create a DataLoader. Batch size/workers are runtime, not method, choices."""

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def random_ood_probe_loader(
    n_samples: int,
    batch_size: int = 256,
    seed: int = 0,
    num_workers: int = 0,
) -> DataLoader:
    """Create random normalized images as cheap OOD probes.

    These are not natural images; they are useful because copied or distilled
    models often share off-manifold behavior that independent models do not.
    """

    generator = torch.Generator().manual_seed(seed)
    x = torch.rand((n_samples, 3, 32, 32), generator=generator)
    mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    y = torch.zeros(n_samples, dtype=torch.long)
    return make_loader(torch.utils.data.TensorDataset(x, y), batch_size=batch_size, shuffle=False, num_workers=num_workers)
