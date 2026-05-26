"""Configuration and documented methodological hyperparameters.

This module only contains non-obvious hyperparameters: values that change the
detector's statistical behavior. Runtime details such as batch size and workers
are intentionally kept in scripts/notebooks, because they are hardware choices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


CIFAR100_MEAN: Tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: Tuple[float, float, float] = (0.2675, 0.2565, 0.2761)
REPO_ID = "SprintML/tml26_task2"
N_SUSPECTS = 360


@dataclass(frozen=True)
class DetectorConfig:
    """Methodological defaults for the ensemble detector.

    These values are the ones to discuss in the report: they control the
    evidence quality and the false-positive/false-negative tradeoff rather than
    merely controlling speed.
    """

    n_negative_seeds: int = 5
    n_probe_clean: int = 5000
    n_probe_ood: int = 2000
    cka_layers: Tuple[str, ...] = (
        "layer1",
        "layer2",
        "layer3",
        "layer4",
        "penultimate",
    )
    anchor_per_class: int = 10
    anchor_margin_quantile: float = 0.70
    pgd_eps_grid: Tuple[float, ...] = (2 / 255, 4 / 255, 8 / 255, 12 / 255)
    pgd_steps: int = 40
    stretch_grid: Tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
    fingerprint_budget: int = 512
    fingerprint_conf_min: float = 0.60
    negative_match_max: float = 0.25
    positive_match_min: float = 0.50
    ensemble_weight_grid: float = 0.05
    score_smoothing_alpha: float = 0.02
    default_family_weights: Dict[str, float] | None = None

    def weights(self) -> Dict[str, float]:
        """Return fallback ensemble weights when calibration is inconclusive."""

        if self.default_family_weights is not None:
            return dict(self.default_family_weights)
        return {
            "fingerprint": 0.28,
            "functional": 0.22,
            "private_signature": 0.18,
            "dataset": 0.15,
            "representation": 0.10,
            "weight": 0.07,
        }


HYPERPARAMETER_NOTES = {
    "n_negative_seeds": (
        "Number of independently trained hard negatives.",
        "Default 5 gives a basic false-positive estimate without making "
        "benchmark generation too large.",
    ),
    "n_probe_clean": (
        "Number of clean CIFAR images used for functional and CKA features.",
        "Default 5000 stabilizes similarity estimates.",
    ),
    "n_probe_ood": (
        "Number of OOD/random probes used for functional similarity.",
        "Default 2000 helps identify copied/distilled behavior beyond normal "
        "CIFAR samples.",
    ),
    "anchor_per_class": (
        "Candidate fingerprint anchors per class.",
        "Default 10 keeps AnaFP-style generation class-balanced.",
    ),
    "anchor_margin_quantile": (
        "Confidence filter for target anchors.",
        "Default top 30% avoids unstable boundary searches.",
    ),
    "pgd_eps_grid": (
        "Perturbation budgets for boundary search.",
        "Defaults [2, 4, 8, 12]/255 cover exact-copy and modified-model regimes.",
    ),
    "pgd_steps": (
        "Strength of PGD boundary search.",
        "Default 40 is reliable for CIFAR-sized images without excessive cost.",
    ),
    "stretch_grid": (
        "How far fingerprints are moved past the target boundary.",
        "Defaults [1.0, 1.25, 1.5, 2.0] approximate AnaFP's "
        "robustness/uniqueness balance.",
    ),
    "fingerprint_budget": (
        "Maximum final fingerprints used to score each suspect.",
        "Default 512 gives statistical signal across 360 suspects.",
    ),
    "negative_match_max": (
        "Maximum independent-model match rate for accepting a fingerprint.",
        "Default 0.25 protects low-FPR detection.",
    ),
    "positive_match_min": (
        "Minimum stolen-variant match rate for accepting a fingerprint.",
        "Default 0.50 keeps fingerprints useful after fine-tuning/distillation.",
    ),
    "default_family_weights": (
        "Fallback feature-family weights.",
        "Fingerprint and functional evidence stay strongest; the optional "
        "private-signature and dataset-inference signals get meaningful weight "
        "when available.",
    ),
}
