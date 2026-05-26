"""AnaFP-style adversarial fingerprint generation and scoring.

This is not a literal reimplementation of the AnaFP paper. It follows the same
core design principle for this assignment:

1. choose target-confident anchors;
2. find target decision-boundary directions;
3. stretch slightly past the boundary;
4. keep fingerprints that are robust on synthetic stolen variants and unique
   against independently trained hard negatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import CIFAR100_MEAN, CIFAR100_STD, DetectorConfig
from .features import functional_features_from_logits


@dataclass
class FingerprintBank:
    """A compact tensor bundle used to score suspect models."""

    anchors: torch.Tensor
    fingerprints: torch.Tensor
    labels: torch.Tensor
    anchor_labels: torch.Tensor
    target_logits: torch.Tensor
    target_conf: torch.Tensor
    source_indices: torch.Tensor
    eps: torch.Tensor
    stretch: torch.Tensor
    positive_match_rate: torch.Tensor | None = None
    negative_match_rate: torch.Tensor | None = None

    def save(self, path: str | Path) -> None:
        """Save the bank with `torch.save`."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path) -> "FingerprintBank":
        """Load a bank saved with :meth:`save`."""

        data = torch.load(path, map_location="cpu")
        return cls(**data)

    def take(self, indices: torch.Tensor) -> "FingerprintBank":
        """Return a subset bank."""

        data = {}
        for key, value in self.__dict__.items():
            if torch.is_tensor(value):
                data[key] = value[indices]
            else:
                data[key] = value
        return FingerprintBank(**data)

    def __len__(self) -> int:
        return int(self.fingerprints.shape[0])


class _IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        x, y = self.dataset[index]
        return x, y, index


def _normalized_bounds(device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD, device=device).view(1, 3, 1, 1)
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    return lower, upper


def _project_linf(
    x_adv: torch.Tensor,
    x0: torch.Tensor,
    eps_raw: float,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    std = torch.tensor(CIFAR100_STD, device=x_adv.device).view(1, 3, 1, 1)
    eps = eps_raw / std
    x_adv = torch.max(torch.min(x_adv, x0 + eps), x0 - eps)
    return torch.max(torch.min(x_adv, upper), lower)


@torch.no_grad()
def select_anchors(
    model: torch.nn.Module,
    dataset: Dataset,
    device: str | torch.device,
    anchor_per_class: int = 10,
    anchor_margin_quantile: float = 0.70,
    batch_size: int = 256,
    num_workers: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select class-balanced, correctly classified, high-margin anchors."""

    model.to(device).eval()
    loader = DataLoader(
        _IndexedDataset(dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    buckets: dict[int, list[tuple[float, int, torch.Tensor, int]]] = {}
    for images, labels, indices in loader:
        logits = model(images.to(device)).cpu()
        preds = logits.argmax(dim=1)
        top2 = logits.topk(2, dim=1).values
        margins = top2[:, 0] - top2[:, 1]
        for image, label, pred, idx, margin in zip(images, labels, preds, indices, margins):
            label_int = int(label)
            if int(pred) != label_int:
                continue
            buckets.setdefault(label_int, []).append((float(margin), int(idx), image.cpu(), label_int))

    selected = []
    for cls in sorted(buckets):
        items = sorted(buckets[cls], key=lambda row: row[0], reverse=True)
        if not items:
            continue
        keep_floor = max(anchor_per_class, int(len(items) * (1.0 - anchor_margin_quantile)))
        items = items[:keep_floor]
        selected.extend(items[:anchor_per_class])

    if not selected:
        raise RuntimeError("No correctly classified anchors found; check model/data preprocessing.")

    images = torch.stack([row[2] for row in selected])
    labels = torch.tensor([row[3] for row in selected], dtype=torch.long)
    indices = torch.tensor([row[1] for row in selected], dtype=torch.long)
    return images, labels, indices


def _pgd_untargeted(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps_raw: float,
    steps: int,
) -> torch.Tensor:
    """Run untargeted PGD in normalized image space."""

    lower, upper = _normalized_bounds(images.device)
    step_raw = eps_raw / max(steps // 4, 1)
    std = torch.tensor(CIFAR100_STD, device=images.device).view(1, 3, 1, 1)
    step = step_raw / std
    x0 = images.detach()
    x_adv = x0.clone().detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), labels)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + step * grad.sign()
        x_adv = _project_linf(x_adv, x0, eps_raw, lower, upper).detach()
    return x_adv


def generate_fingerprint_candidates(
    model: torch.nn.Module,
    dataset: Dataset,
    device: str | torch.device,
    config: DetectorConfig,
    batch_size: int = 128,
    num_workers: int = 2,
) -> FingerprintBank:
    """Generate AnaFP-style stretched boundary candidates from the target model."""

    model.to(device).eval()
    anchors, anchor_labels, source_indices = select_anchors(
        model=model,
        dataset=dataset,
        device=device,
        anchor_per_class=config.anchor_per_class,
        anchor_margin_quantile=config.anchor_margin_quantile,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    fp_images: list[torch.Tensor] = []
    fp_anchors: list[torch.Tensor] = []
    fp_labels: list[torch.Tensor] = []
    fp_anchor_labels: list[torch.Tensor] = []
    fp_logits: list[torch.Tensor] = []
    fp_conf: list[torch.Tensor] = []
    fp_indices: list[torch.Tensor] = []
    fp_eps: list[torch.Tensor] = []
    fp_stretch: list[torch.Tensor] = []
    lower, upper = _normalized_bounds(device)

    for start in range(0, anchors.shape[0], batch_size):
        x = anchors[start : start + batch_size].to(device)
        y = anchor_labels[start : start + batch_size].to(device)
        idx = source_indices[start : start + batch_size]
        for eps_raw in config.pgd_eps_grid:
            boundary = _pgd_untargeted(model, x, y, eps_raw=eps_raw, steps=config.pgd_steps)
            direction = boundary - x
            for stretch in config.stretch_grid:
                candidate = torch.max(torch.min(x + stretch * direction, upper), lower)
                with torch.no_grad():
                    logits = model(candidate)
                    probs = F.softmax(logits, dim=1)
                    labels = logits.argmax(dim=1)
                    conf = probs.gather(1, labels[:, None]).squeeze(1)
                changed = labels.ne(y) & conf.ge(config.fingerprint_conf_min)
                if not bool(changed.any()):
                    continue
                fp_images.append(candidate[changed].detach().cpu())
                fp_anchors.append(x[changed].detach().cpu())
                fp_labels.append(labels[changed].detach().cpu())
                fp_anchor_labels.append(y[changed].detach().cpu())
                fp_logits.append(logits[changed].detach().cpu())
                fp_conf.append(conf[changed].detach().cpu())
                fp_indices.append(idx[changed.cpu()].detach().cpu())
                fp_eps.append(torch.full((int(changed.sum()),), float(eps_raw)))
                fp_stretch.append(torch.full((int(changed.sum()),), float(stretch)))

    if not fp_images:
        raise RuntimeError("No fingerprint candidates survived confidence filtering.")

    return FingerprintBank(
        anchors=torch.cat(fp_anchors, dim=0),
        fingerprints=torch.cat(fp_images, dim=0),
        labels=torch.cat(fp_labels, dim=0),
        anchor_labels=torch.cat(fp_anchor_labels, dim=0),
        target_logits=torch.cat(fp_logits, dim=0),
        target_conf=torch.cat(fp_conf, dim=0),
        source_indices=torch.cat(fp_indices, dim=0),
        eps=torch.cat(fp_eps, dim=0),
        stretch=torch.cat(fp_stretch, dim=0),
    )


@torch.no_grad()
def _predictions_for_bank(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: str | torch.device,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.to(device).eval()
    preds: list[torch.Tensor] = []
    logits_out: list[torch.Tensor] = []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start : start + batch_size].to(device)
        logits = model(batch)
        logits_out.append(logits.cpu())
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds, dim=0), torch.cat(logits_out, dim=0)


def _match_rates(
    models: Sequence[torch.nn.Module],
    bank: FingerprintBank,
    device: str | torch.device,
    batch_size: int,
) -> torch.Tensor:
    if not models:
        return torch.ones(len(bank))
    matches = []
    for model in models:
        preds, _ = _predictions_for_bank(model, bank.fingerprints, device, batch_size=batch_size)
        matches.append(preds.eq(bank.labels).float())
    return torch.stack(matches, dim=0).mean(dim=0)


def filter_fingerprints(
    bank: FingerprintBank,
    positive_models: Sequence[torch.nn.Module],
    negative_models: Sequence[torch.nn.Module],
    device: str | torch.device,
    config: DetectorConfig,
    batch_size: int = 256,
) -> FingerprintBank:
    """Keep fingerprints that pass robustness and uniqueness filters."""

    pos = _match_rates(positive_models, bank, device, batch_size=batch_size)
    neg = _match_rates(negative_models, bank, device, batch_size=batch_size)
    keep = pos.ge(config.positive_match_min) & neg.le(config.negative_match_max)
    if not bool(keep.any()):
        # Fallback: keep the most confident target fingerprints, but preserve
        # match rates so the notebook exposes why calibration was weak.
        order = torch.argsort(bank.target_conf, descending=True)[: config.fingerprint_budget]
    else:
        quality = pos - neg + 0.05 * bank.target_conf
        order = torch.argsort(quality.masked_fill(~keep, -1e9), descending=True)
        order = order[: config.fingerprint_budget]
    filtered = bank.take(order)
    filtered.positive_match_rate = pos[order]
    filtered.negative_match_rate = neg[order]
    return filtered


def score_fingerprints(
    suspect: torch.nn.Module,
    bank: FingerprintBank,
    device: str | torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    """Score one suspect on an accepted fingerprint bank."""

    fp_preds, fp_logits = _predictions_for_bank(suspect, bank.fingerprints, device, batch_size=batch_size)
    anchor_preds, _ = _predictions_for_bank(suspect, bank.anchors, device, batch_size=batch_size)
    probs = F.softmax(fp_logits, dim=1)
    suspect_conf = probs.gather(1, bank.labels[:, None]).squeeze(1)
    conf_agreement = 1.0 / (1.0 + (suspect_conf - bank.target_conf).abs())
    behavior_shift = anchor_preds.eq(bank.anchor_labels) & fp_preds.eq(bank.labels)
    out = {
        "fp_target_label_match": float(fp_preds.eq(bank.labels).float().mean().item()),
        "fp_anchor_label_match": float(anchor_preds.eq(bank.anchor_labels).float().mean().item()),
        "fp_behavior_shift_match": float(behavior_shift.float().mean().item()),
        "fp_conf_agreement": float(conf_agreement.mean().item()),
    }
    out.update(functional_features_from_logits(bank.target_logits, fp_logits, prefix="fp"))
    return out
