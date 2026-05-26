"""Target-private functional signature features.

These features compare the target and a suspect model on two sets:

1. target-private CIFAR-100 training images from `train_main_idx.json`;
2. fresh CIFAR-100 test images.

The detector already measures target/suspect similarity on public clean and OOD
probes. This module adds a more theft-focused question: does the suspect match
the target especially well on the target's own training images?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from .features import functional_features_from_logits


@dataclass(frozen=True)
class PrivateSignatureConfig:
    """Methodological defaults for the private-signature probe."""

    n_private: int = 5000
    n_public: int = 5000
    seed: int = 321


def _safe_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return Pearson correlation, or 0 when a vector is constant."""

    a = a.float()
    b = b.float()
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if float(denom) <= 1e-12:
        return 0.0
    return float((torch.dot(a, b) / denom).item())


def _confidence(logits: torch.Tensor) -> torch.Tensor:
    """Return top-1 softmax confidence for each sample."""

    return F.softmax(logits.float(), dim=1).max(dim=1).values


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    """Return predictive entropy for each sample."""

    probs = F.softmax(logits.float(), dim=1)
    return -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)


def _margin(logits: torch.Tensor) -> torch.Tensor:
    """Return top-1 minus top-2 logit margin for each sample."""

    top2 = logits.float().topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def _absdiff_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Convert mean absolute difference into a higher-is-more-similar score."""

    return float((1.0 / (1.0 + (a.float() - b.float()).abs().mean())).item())


def _mistake_match(target_logits: torch.Tensor, suspect_logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Agreement rate on samples where the target is wrong.

    Target-specific mistakes are useful because independent models may share
    accuracy but should less often share the victim's exact unusual errors.
    """

    target_pred = target_logits.argmax(dim=1)
    suspect_pred = suspect_logits.argmax(dim=1)
    mistakes = target_pred.ne(labels.long())
    if not bool(mistakes.any()):
        return 0.0
    return float(suspect_pred[mistakes].eq(target_pred[mistakes]).float().mean().item())


def _stat_features(
    target_logits: torch.Tensor,
    suspect_logits: torch.Tensor,
    labels: torch.Tensor,
    prefix: str,
) -> Dict[str, float]:
    """Compare confidence, entropy, margins, and mistakes for one split."""

    target_conf = _confidence(target_logits)
    suspect_conf = _confidence(suspect_logits)
    target_entropy = _entropy(target_logits)
    suspect_entropy = _entropy(suspect_logits)
    target_margin = _margin(target_logits)
    suspect_margin = _margin(suspect_logits)
    return {
        f"{prefix}_conf_corr": _safe_corr(target_conf, suspect_conf),
        f"{prefix}_entropy_corr": _safe_corr(target_entropy, suspect_entropy),
        f"{prefix}_margin_absdiff_sim": _absdiff_similarity(target_margin, suspect_margin),
        f"{prefix}_conf_absdiff_sim": _absdiff_similarity(target_conf, suspect_conf),
        f"{prefix}_mistake_match": _mistake_match(target_logits, suspect_logits, labels),
    }


def _add_gap_features(
    out: Dict[str, float],
    private_prefix: str = "ps_private",
    public_prefix: str = "ps_public",
) -> None:
    """Add private-minus-public gaps for every shared feature suffix."""

    for private_key, private_value in list(out.items()):
        if not private_key.startswith(f"{private_prefix}_"):
            continue
        suffix = private_key[len(private_prefix) + 1 :]
        public_key = f"{public_prefix}_{suffix}"
        if public_key in out:
            out[f"ps_{suffix}_gap"] = float(private_value - out[public_key])


def private_signature_features_from_logits(
    target_private_logits: torch.Tensor,
    suspect_private_logits: torch.Tensor,
    private_labels: torch.Tensor,
    target_public_logits: torch.Tensor,
    suspect_public_logits: torch.Tensor,
    public_labels: torch.Tensor,
) -> Dict[str, float]:
    """Compute target-private functional signature features for one suspect."""

    out: Dict[str, float] = {}
    out.update(functional_features_from_logits(target_private_logits, suspect_private_logits, prefix="ps_private"))
    out.update(functional_features_from_logits(target_public_logits, suspect_public_logits, prefix="ps_public"))
    out.update(_stat_features(target_private_logits, suspect_private_logits, private_labels, "ps_private"))
    out.update(_stat_features(target_public_logits, suspect_public_logits, public_labels, "ps_public"))
    _add_gap_features(out)
    return out
