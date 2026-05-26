"""Dataset-inference style features for stolen-model detection.

The paper the user shared uses Gaussian Mixture Models (GMMs) over encoder
representations to test whether a candidate model treats the victim's private
training data differently from fresh test data. This module adapts that idea to
the assignment's supervised CIFAR-100 classifiers.

For each suspect model, we:
1. split the target's private training indices into DP2 and DP1;
2. fit a small diagonal GMM on suspect logits from DP2;
3. compare log-likelihoods of suspect logits on DP1 vs CIFAR-100 test data DN;
4. also compute simpler train-vs-test gaps in confidence, margin, entropy, and
   true-label loss.

Higher feature values mean "more target-training-set-specific behavior", which
is evidence of theft or derivation, but these features must be combined with
other evidence because independent models can also overfit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DatasetInferenceConfig:
    """Methodological defaults for the fast dataset-inference experiment."""

    n_gmm_fit: int = 5000
    n_private_eval: int = 5000
    n_public_eval: int = 5000
    n_components: int = 8
    n_em_iter: int = 35
    reg_covar: float = 1e-3
    seed: int = 123


class DiagGMM(NamedTuple):
    """Small diagonal-covariance GMM container."""

    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray


def _logsumexp(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Stable logsumexp implemented without scipy/sklearn dependencies."""

    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _component_log_probs(x: np.ndarray, gmm: DiagGMM) -> np.ndarray:
    """Return log p(x, component) for every sample/component."""

    x = x[:, None, :]
    means = gmm.means[None, :, :]
    variances = np.maximum(gmm.variances[None, :, :], 1e-12)
    log_det = np.log(variances).sum(axis=2)
    sq_mahal = (((x - means) ** 2) / variances).sum(axis=2)
    dim = gmm.means.shape[1]
    return np.log(gmm.weights[None, :] + 1e-12) - 0.5 * (
        dim * np.log(2.0 * np.pi) + log_det + sq_mahal
    )


def fit_diag_gmm(
    x: np.ndarray,
    n_components: int = 8,
    n_iter: int = 35,
    reg_covar: float = 1e-3,
    seed: int = 123,
) -> DiagGMM:
    """Fit a small diagonal GMM using EM.

    This avoids adding a scikit-learn dependency and is fast enough for
    100-dimensional CIFAR logits.
    """

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {x.shape}")
    n_samples, dim = x.shape
    k = min(n_components, max(n_samples, 1))
    rng = np.random.default_rng(seed)
    init = rng.choice(n_samples, size=k, replace=n_samples < k)
    means = x[init].copy()
    variances = np.tile(x.var(axis=0, keepdims=True) + reg_covar, (k, 1))
    weights = np.full(k, 1.0 / k)

    for _ in range(n_iter):
        log_resp = _component_log_probs(x, DiagGMM(weights, means, variances))
        log_norm = _logsumexp(log_resp, axis=1)
        resp = np.exp(log_resp - log_norm[:, None])
        nk = resp.sum(axis=0) + 1e-8
        weights = nk / nk.sum()
        means = (resp.T @ x) / nk[:, None]
        diff = x[:, None, :] - means[None, :, :]
        variances = (resp[:, :, None] * diff * diff).sum(axis=0) / nk[:, None]
        variances = np.maximum(variances, reg_covar)

    return DiagGMM(weights=weights, means=means, variances=variances)


def score_diag_gmm(x: np.ndarray, gmm: DiagGMM) -> np.ndarray:
    """Return per-sample log-likelihood under a fitted diagonal GMM."""

    return _logsumexp(_component_log_probs(np.asarray(x, dtype=np.float64), gmm), axis=1)


def normalize_logits_for_density(
    fit_logits: np.ndarray,
    *other_logits: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Standardize and L2-normalize logits before density estimation.

    Standardization uses only DP2, the GMM fitting split. L2 normalization makes
    the GMM focus more on logit direction/shape and less on raw scale.
    """

    fit = np.asarray(fit_logits, dtype=np.float64)
    mean = fit.mean(axis=0, keepdims=True)
    std = fit.std(axis=0, keepdims=True) + 1e-6

    def transform(x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - mean) / std
        norm = np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
        return z / norm

    return (transform(fit),) + tuple(transform(x) for x in other_logits)


@torch.no_grad()
def collect_logits_and_stats(
    model: torch.nn.Module,
    loader,
    device: str | torch.device,
) -> Dict[str, np.ndarray]:
    """Collect logits and simple confidence/loss statistics for a loader."""

    model.to(device).eval()
    logits_out = []
    labels_out = []
    for images, labels in loader:
        logits = model(images.to(device)).detach().cpu()
        logits_out.append(logits)
        labels_out.append(labels.detach().cpu())

    logits = torch.cat(logits_out, dim=0).float()
    labels = torch.cat(labels_out, dim=0).long()
    probs = F.softmax(logits, dim=1)
    top2 = logits.topk(2, dim=1).values
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
    losses = F.cross_entropy(logits, labels, reduction="none")
    return {
        "logits": logits.numpy(),
        "labels": labels.numpy(),
        "confidence": probs.max(dim=1).values.numpy(),
        "margin": (top2[:, 0] - top2[:, 1]).numpy(),
        "entropy": entropy.numpy(),
        "loss": losses.numpy(),
    }


def dataset_inference_features_from_stats(
    fit_stats: Dict[str, np.ndarray],
    private_stats: Dict[str, np.ndarray],
    public_stats: Dict[str, np.ndarray],
    config: DatasetInferenceConfig,
    seed_offset: int = 0,
) -> Dict[str, float]:
    """Compute GMM and train-vs-test gap features for one model."""

    fit_x, private_x, public_x = normalize_logits_for_density(
        fit_stats["logits"],
        private_stats["logits"],
        public_stats["logits"],
    )
    gmm = fit_diag_gmm(
        fit_x,
        n_components=config.n_components,
        n_iter=config.n_em_iter,
        reg_covar=config.reg_covar,
        seed=config.seed + seed_offset,
    )
    private_ll = score_diag_gmm(private_x, gmm)
    public_ll = score_diag_gmm(public_x, gmm)
    pooled = np.sqrt(private_ll.var(ddof=1) / len(private_ll) + public_ll.var(ddof=1) / len(public_ll))
    ll_gap = float(private_ll.mean() - public_ll.mean())
    ll_t = float(ll_gap / max(pooled, 1e-8))

    confidence_gap = float(private_stats["confidence"].mean() - public_stats["confidence"].mean())
    margin_gap = float(private_stats["margin"].mean() - public_stats["margin"].mean())
    entropy_gap = float(public_stats["entropy"].mean() - private_stats["entropy"].mean())
    loss_gap = float(public_stats["loss"].mean() - private_stats["loss"].mean())

    return {
        "di_logit_ll_gap": ll_gap,
        "di_logit_ll_t": ll_t,
        "di_logit_private_ll_mean": float(private_ll.mean()),
        "di_logit_public_ll_mean": float(public_ll.mean()),
        "di_logit_private_ll_median": float(np.median(private_ll)),
        "di_logit_public_ll_median": float(np.median(public_ll)),
        "di_logit_median_gap": float(np.median(private_ll) - np.median(public_ll)),
        "di_confidence_gap": confidence_gap,
        "di_margin_gap": margin_gap,
        "di_entropy_gap": entropy_gap,
        "di_loss_gap": loss_gap,
    }
