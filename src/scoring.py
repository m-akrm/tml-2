"""Scoring, calibration, and low-FPR validation utilities."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


FEATURE_GROUPS: Dict[str, list[str]] = {
    "private_signature": [
        "ps_private_logit_cos",
        "ps_private_kl_sim",
        "ps_private_top1_agreement",
        "ps_private_top5_overlap",
        "ps_private_margin_corr",
        "ps_private_conf_corr",
        "ps_private_entropy_corr",
        "ps_private_margin_absdiff_sim",
        "ps_private_conf_absdiff_sim",
        "ps_private_mistake_match",
        "ps_logit_cos_gap",
        "ps_kl_sim_gap",
        "ps_top1_agreement_gap",
        "ps_top5_overlap_gap",
        "ps_margin_corr_gap",
        "ps_conf_corr_gap",
        "ps_entropy_corr_gap",
        "ps_margin_absdiff_sim_gap",
        "ps_conf_absdiff_sim_gap",
        "ps_mistake_match_gap",
    ],
    "dataset": [
        "di_logit_ll_gap",
        "di_logit_ll_t",
        "di_logit_median_gap",
        "di_confidence_gap",
        "di_margin_gap",
        "di_entropy_gap",
        "di_loss_gap",
    ],
    "weight": [
        "weight_cos_all",
        "weight_l2sim_all",
        "weight_cos_conv",
        "weight_cos_bn",
        "weight_cos_fc",
    ],
    "representation": [
        "cka_layer1",
        "cka_layer2",
        "cka_layer3",
        "cka_layer4",
        "cka_penultimate",
        "cka_mean",
    ],
    "functional": [
        "clean_logit_cos",
        "clean_kl_sim",
        "clean_top1_agreement",
        "clean_top5_overlap",
        "clean_margin_corr",
        "ood_logit_cos",
        "ood_kl_sim",
        "ood_top1_agreement",
        "ood_top5_overlap",
        "ood_margin_corr",
    ],
    "fingerprint": [
        "fp_target_label_match",
        "fp_anchor_label_match",
        "fp_behavior_shift_match",
        "fp_conf_agreement",
        "fp_logit_cos",
        "fp_kl_sim",
        "fp_top1_agreement",
        "fp_top5_overlap",
        "fp_margin_corr",
    ],
}


def tpr_at_fpr(labels: Sequence[int], scores: Sequence[float], fpr: float = 0.05) -> float:
    """Compute TPR at a target FPR by thresholding descending scores."""

    y = np.asarray(labels).astype(int)
    s = np.asarray(scores).astype(float)
    positives = max(int((y == 1).sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    valid = fp / negatives <= fpr
    if not valid.any():
        return 0.0
    return float((tp[valid].max() / positives))


def robust_zscore(
    values: pd.Series,
    reference: pd.Series | None = None,
) -> pd.Series:
    """Robustly normalize a feature using median and MAD."""

    ref = values if reference is None else reference
    median = float(np.nanmedian(ref))
    mad = float(np.nanmedian(np.abs(ref - median)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.nanstd(ref) + 1e-6)
    return (values - median) / scale


def _sigmoid(series: pd.Series, temperature: float = 2.0) -> pd.Series:
    """Map robust z-scores to [0, 1] without letting extreme values explode."""

    x = np.clip(series.astype(float) / max(temperature, 1e-6), -30, 30)
    return pd.Series(1.0 / (1.0 + np.exp(-x)), index=series.index)


def build_family_scores(
    feature_df: pd.DataFrame,
    calibration_df: pd.DataFrame | None = None,
    feature_groups: Mapping[str, Sequence[str]] = FEATURE_GROUPS,
    rank_weight: float = 0.65,
    family_mean_weight: float = 0.70,
) -> pd.DataFrame:
    """Convert raw higher-is-target-like features into family percentile scores.

    If calibration negatives are available, robust z-scores are anchored to
    those negatives. This makes a score mean "how unusual relative to hard
    independent models" rather than simply "large raw similarity".
    """

    out = pd.DataFrame(index=feature_df.index)
    negative_ref = None
    if calibration_df is not None and "label" in calibration_df:
        negative_ref = calibration_df[calibration_df["label"].astype(int) == 0]

    for family, columns in feature_groups.items():
        present = [col for col in columns if col in feature_df.columns]
        if not present:
            continue
        oriented = []
        for col in present:
            ref_col = None
            if negative_ref is not None and col in negative_ref:
                ref_col = negative_ref[col]
            z = robust_zscore(feature_df[col].astype(float), reference=ref_col)
            rank_score = z.rank(pct=True)

            # The rank component is strong for leaderboard-style ordering, but
            # it ignores how far a suspect is from independent calibration
            # negatives. The sigmoid component reintroduces that absolute
            # "above hard negatives" evidence when calibration is available.
            calibrated_score = _sigmoid(z) if ref_col is not None else rank_score
            oriented.append(rank_weight * rank_score + (1.0 - rank_weight) * calibrated_score)

        family_feature_scores = pd.concat(oriented, axis=1)
        mean_score = family_feature_scores.mean(axis=1)
        max_score = family_feature_scores.max(axis=1)

        # Mean protects against noisy one-off features; max helps stolen models
        # that only light up one signal inside a family, e.g. direct copies for
        # weight features or distillation for functional/fingerprint features.
        out[f"{family}_score"] = family_mean_weight * mean_score + (1.0 - family_mean_weight) * max_score
    return out


def default_weights() -> Dict[str, float]:
    """Fallback family weights when calibration is absent or unstable."""

    return {
        "fingerprint": 0.28,
        "functional": 0.22,
        "private_signature": 0.18,
        "dataset": 0.15,
        "representation": 0.10,
        "weight": 0.07,
    }


def _family_columns(family_scores: pd.DataFrame) -> list[str]:
    """Return available family score columns in a stable order."""

    preferred = [
        "fingerprint_score",
        "functional_score",
        "private_signature_score",
        "dataset_score",
        "representation_score",
        "weight_score",
    ]
    return [col for col in preferred if col in family_scores.columns]


def _smooth(score: pd.Series, smoothing_alpha: float) -> pd.Series:
    """Keep scores continuous and avoid exact 0/1 endpoints."""

    if smoothing_alpha:
        return (1.0 - smoothing_alpha) * score + smoothing_alpha * 0.5
    return score


def ensemble_score(
    family_scores: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    smoothing_alpha: float = 0.02,
    method: str = "weighted_mean",
) -> pd.Series:
    """Combine family scores into a continuous stealing-confidence score.

    Supported methods:
    - `weighted_mean`: original weighted average.
    - `equal_mean`: plain average of available family scores.
    - `top2_mean`: average of the two strongest evidence families.
    - `max_family`: union-style score; useful diagnostically but noisier.
    - `noisy_or`: probabilistic union of evidence families.
    - `hybrid_mean_top2`: recommended default for this task. It combines the
      stable weighted mean with a top-2 evidence score so distilled/fine-tuned
      models are not overly punished for weak weight similarity.
    """

    weights = dict(weights or default_weights())
    family_cols = _family_columns(family_scores)
    if not family_cols:
        raise ValueError("No family score columns are available.")

    matrix = family_scores[family_cols].astype(float)

    if method == "equal_mean":
        return _smooth(matrix.mean(axis=1), smoothing_alpha)

    if method == "top2_mean":
        k = min(2, len(family_cols))
        topk = np.sort(matrix.to_numpy(), axis=1)[:, -k:]
        return _smooth(pd.Series(topk.mean(axis=1), index=family_scores.index), smoothing_alpha)

    if method == "max_family":
        return _smooth(matrix.max(axis=1), smoothing_alpha)

    if method == "noisy_or":
        clipped = matrix.clip(0.0, 1.0)
        score = 1.0 - (1.0 - clipped).prod(axis=1)
        return _smooth(score, smoothing_alpha)

    total = 0.0
    score = pd.Series(0.0, index=family_scores.index)
    for family, weight in weights.items():
        col = f"{family}_score"
        if col in family_scores:
            score += float(weight) * family_scores[col].astype(float)
            total += float(weight)
    if total <= 0:
        raise ValueError("No family score columns matched the provided weights.")
    weighted = score / total

    if method == "weighted_mean":
        return _smooth(weighted, smoothing_alpha)

    if method == "hybrid_mean_top2":
        k = min(2, len(family_cols))
        topk = np.sort(matrix.to_numpy(), axis=1)[:, -k:]
        top2 = pd.Series(topk.mean(axis=1), index=family_scores.index)
        max_family = matrix.max(axis=1)
        hybrid = 0.55 * weighted + 0.30 * top2 + 0.15 * max_family
        return _smooth(hybrid, smoothing_alpha)

    raise ValueError(f"Unknown ensemble method: {method}")


def ensemble_score_variants(
    family_scores: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    smoothing_alpha: float = 0.02,
) -> pd.DataFrame:
    """Return several reasonable score variants from the same feature table."""

    methods = [
        "hybrid_mean_top2",
        "weighted_mean",
        "equal_mean",
        "top2_mean",
        "max_family",
        "noisy_or",
    ]
    return pd.DataFrame(
        {
            method: ensemble_score(
                family_scores,
                weights=weights,
                smoothing_alpha=smoothing_alpha,
                method=method,
            )
            for method in methods
        },
        index=family_scores.index,
    )


def _rank01(series: pd.Series) -> pd.Series:
    """Percentile rank helper for raw feature columns."""

    return series.astype(float).rank(pct=True)


def _raw_clip01(series: pd.Series) -> pd.Series:
    """Clip raw agreement-like features into [0, 1]."""

    return series.astype(float).clip(0.0, 1.0)


def raw_signal_score_variants(
    feature_df: pd.DataFrame,
    family_scores: pd.DataFrame | None = None,
    weights: Mapping[str, float] | None = None,
    smoothing_alpha: float = 0.02,
) -> pd.DataFrame:
    """Create additional heuristic scores from raw feature columns.

    These variants are useful when the family-score average looks too blunt.
    They explicitly separate several stolen-model mechanisms:

    - exact/function-preserving behavior;
    - weight lineage from direct copies and fine-tunes;
    - fingerprint-heavy distillation-like behavior;
    - target-private functional signatures;
    - dataset-inference style private/public behavior gaps.
    """

    required = {
        "clean_top1_agreement",
        "ood_top1_agreement",
        "fp_target_label_match",
        "fp_kl_sim",
        "fp_logit_cos",
        "fp_conf_agreement",
        "weight_cos_all",
        "weight_l2sim_all",
        "weight_cos_conv",
        "weight_cos_fc",
        "cka_mean",
    }
    missing = sorted(required - set(feature_df.columns))
    if missing:
        raise ValueError(f"Missing raw feature columns for raw score variants: {missing}")

    if family_scores is None:
        family_scores = build_family_scores(feature_df)
    base = ensemble_score(
        family_scores,
        weights=weights or default_weights(),
        smoothing_alpha=0.0,
        method="hybrid_mean_top2",
    )

    function_exact = pd.concat(
        [
            _raw_clip01(feature_df["clean_top1_agreement"]),
            _raw_clip01(feature_df["ood_top1_agreement"]),
            _raw_clip01(feature_df["fp_target_label_match"]),
            _raw_clip01(feature_df["fp_kl_sim"]),
            _raw_clip01(feature_df["cka_mean"]),
        ],
        axis=1,
    ).min(axis=1)

    weight_lineage = pd.concat(
        [
            _rank01(feature_df["weight_cos_all"]),
            _rank01(feature_df["weight_l2sim_all"]),
            _rank01(feature_df["weight_cos_conv"]),
            _rank01(feature_df["weight_cos_fc"]),
        ],
        axis=1,
    ).mean(axis=1)

    fingerprint_lineage = (
        0.50 * _rank01(feature_df["fp_target_label_match"])
        + 0.25 * _rank01(feature_df["fp_kl_sim"])
        + 0.15 * _rank01(feature_df["fp_logit_cos"])
        + 0.10 * _rank01(feature_df["fp_conf_agreement"])
    )

    functional_lineage = (
        0.35 * _rank01(feature_df["ood_top1_agreement"])
        + 0.25 * _rank01(feature_df["ood_logit_cos"])
        + 0.25 * _rank01(feature_df["clean_top1_agreement"])
        + 0.15 * _rank01(feature_df["clean_logit_cos"])
    )

    dataset_cols = [
        "di_logit_ll_gap",
        "di_logit_ll_t",
        "di_logit_median_gap",
        "di_confidence_gap",
        "di_margin_gap",
        "di_entropy_gap",
        "di_loss_gap",
    ]
    if all(col in feature_df.columns for col in dataset_cols):
        dataset_lineage = (
            0.30 * _rank01(feature_df["di_logit_ll_t"])
            + 0.20 * _rank01(feature_df["di_logit_ll_gap"])
            + 0.15 * _rank01(feature_df["di_logit_median_gap"])
            + 0.15 * _rank01(feature_df["di_loss_gap"])
            + 0.10 * _rank01(feature_df["di_confidence_gap"])
            + 0.05 * _rank01(feature_df["di_margin_gap"])
            + 0.05 * _rank01(feature_df["di_entropy_gap"])
        )
    else:
        dataset_lineage = pd.Series(0.0, index=feature_df.index)

    private_signature_cols = [
        "ps_private_logit_cos",
        "ps_private_kl_sim",
        "ps_private_top1_agreement",
        "ps_private_margin_corr",
        "ps_private_conf_corr",
        "ps_logit_cos_gap",
        "ps_kl_sim_gap",
        "ps_top1_agreement_gap",
        "ps_margin_corr_gap",
        "ps_conf_corr_gap",
        "ps_mistake_match_gap",
    ]
    if all(col in feature_df.columns for col in private_signature_cols):
        private_signature_lineage = (
            0.18 * _rank01(feature_df["ps_private_logit_cos"])
            + 0.16 * _rank01(feature_df["ps_private_kl_sim"])
            + 0.13 * _rank01(feature_df["ps_private_top1_agreement"])
            + 0.09 * _rank01(feature_df["ps_private_margin_corr"])
            + 0.07 * _rank01(feature_df["ps_private_conf_corr"])
            + 0.14 * _rank01(feature_df["ps_logit_cos_gap"])
            + 0.10 * _rank01(feature_df["ps_kl_sim_gap"])
            + 0.06 * _rank01(feature_df["ps_top1_agreement_gap"])
            + 0.04 * _rank01(feature_df["ps_margin_corr_gap"])
            + 0.02 * _rank01(feature_df["ps_conf_corr_gap"])
            + 0.01 * _rank01(feature_df["ps_mistake_match_gap"])
        )
    else:
        private_signature_lineage = pd.Series(0.0, index=feature_df.index)

    target_behavior_support = pd.concat([fingerprint_lineage, functional_lineage], axis=1).max(axis=1)
    dataset_consistent_lineage = dataset_lineage * (0.50 + 0.50 * target_behavior_support)
    private_signature_consistent_lineage = private_signature_lineage * (0.75 + 0.25 * target_behavior_support)

    precision_tiered = pd.concat(
        [
            function_exact,
            0.95 * weight_lineage,
            0.90 * fingerprint_lineage,
            0.85 * functional_lineage,
            0.88 * private_signature_consistent_lineage,
            0.80 * dataset_consistent_lineage,
        ],
        axis=1,
    ).max(axis=1)
    precision_tiered = 0.85 * precision_tiered + 0.15 * base

    fingerprint_weighted = (
        0.40 * fingerprint_lineage
        + 0.18 * functional_lineage
        + 0.15 * private_signature_lineage
        + 0.12 * dataset_lineage
        + 0.08 * weight_lineage
        + 0.07 * _rank01(feature_df["cka_mean"])
    )

    strict_intersection = (
        0.50 * function_exact
        + 0.18 * weight_lineage
        + 0.18 * fingerprint_lineage
        + 0.08 * private_signature_lineage
        + 0.06 * dataset_lineage
    )

    out = pd.DataFrame(
        {
            "precision_tiered": precision_tiered,
            "fingerprint_weighted": fingerprint_weighted,
            "strict_intersection": strict_intersection,
            "private_signature_lineage": private_signature_lineage,
            "private_signature_consistent_lineage": private_signature_consistent_lineage,
            "dataset_lineage": dataset_lineage,
            "dataset_consistent_lineage": dataset_consistent_lineage,
        },
        index=feature_df.index,
    )
    return out.apply(lambda col: _smooth(col, smoothing_alpha))


def _weight_grid(families: Sequence[str], step: float) -> Iterable[Dict[str, float]]:
    """Yield non-negative family weights that sum to one."""

    units = int(round(1.0 / step))
    families = list(families)

    def rec(prefix: list[int], remaining: int, slots_left: int):
        if slots_left == 1:
            yield prefix + [remaining]
            return
        for value in range(remaining + 1):
            yield from rec(prefix + [value], remaining - value, slots_left - 1)

    for vals in rec([], units, len(families)):
        if sum(vals) == 0:
            continue
        yield {family: val / units for family, val in zip(families, vals)}


def tune_family_weights_leave_one_family_out(
    calibration_features: pd.DataFrame,
    family_scores: pd.DataFrame,
    step: float = 0.05,
    fpr: float = 0.05,
) -> Dict[str, float]:
    """Tune ensemble weights using leave-one-attack-family-out validation."""

    if not {"label", "attack_family"}.issubset(calibration_features.columns):
        return default_weights()
    n_pos = int((calibration_features["label"].astype(int) == 1).sum())
    n_neg = int((calibration_features["label"].astype(int) == 0).sum())

    # With only five negatives, TPR@5%FPR allows zero false positives and the
    # grid search can easily pick a brittle weight-only solution. In that small
    # regime a method prior is more reliable than "calibrated" weights.
    if n_pos < 8 or n_neg < 10:
        return default_weights()

    families = ["fingerprint", "functional", "private_signature", "dataset", "representation", "weight"]
    attack_families = sorted(
        set(calibration_features.loc[calibration_features["label"].astype(int) == 1, "attack_family"])
    )
    if len(attack_families) < 2:
        return default_weights()

    best_weights = default_weights()
    best_score = -1.0
    labels = calibration_features["label"].astype(int).to_numpy()
    for weights in _weight_grid(families, step):
        heldout_scores = []
        score_series = ensemble_score(family_scores, weights=weights, smoothing_alpha=0.0)
        for attack in attack_families:
            mask = (calibration_features["label"].astype(int) == 0) | (
                calibration_features["attack_family"] == attack
            )
            if mask.sum() < 2:
                continue
            heldout_scores.append(
                tpr_at_fpr(
                    calibration_features.loc[mask, "label"].astype(int),
                    score_series.loc[mask],
                    fpr=fpr,
                )
            )
        mean_score = float(np.mean(heldout_scores)) if heldout_scores else 0.0
        if mean_score > best_score:
            best_score = mean_score
            best_weights = weights
    return best_weights


def ablation_table(
    calibration_features: pd.DataFrame,
    family_scores: pd.DataFrame,
    weights: Mapping[str, float],
    fpr: float = 0.05,
) -> pd.DataFrame:
    """Evaluate each family and the full ensemble on calibration labels."""

    rows = []
    labels = calibration_features["label"].astype(int)
    for col in family_scores.columns:
        rows.append(
            {
                "model": col,
                "tpr_at_5fpr": tpr_at_fpr(labels, family_scores[col], fpr=fpr),
            }
        )
    rows.append(
        {
            "model": "ensemble",
            "tpr_at_5fpr": tpr_at_fpr(labels, ensemble_score(family_scores, weights=weights), fpr=fpr),
        }
    )
    return pd.DataFrame(rows).sort_values("tpr_at_5fpr", ascending=False)
