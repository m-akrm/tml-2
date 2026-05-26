"""Feature extraction for the ensemble stolen-model detector."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence

import torch
import torch.nn.functional as F


def _flatten_tensors(state: Mapping[str, torch.Tensor], predicate) -> torch.Tensor:
    pieces = [
        tensor.detach().float().cpu().flatten()
        for name, tensor in state.items()
        if predicate(name, tensor) and tensor.is_floating_point()
    ]
    if not pieces:
        return torch.zeros(1)
    return torch.cat(pieces)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0.0
    a = a[:n].float()
    b = b[:n].float()
    denom = a.norm() * b.norm()
    return float((torch.dot(a, b) / denom.clamp_min(1e-12)).item())


def _normalized_l2_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0.0
    a = a[:n].float()
    b = b[:n].float()
    dist = (a - b).norm() / (a.norm() + b.norm()).clamp_min(1e-12)
    return float((1.0 / (1.0 + dist)).item())


def weight_features(target: torch.nn.Module, suspect: torch.nn.Module) -> Dict[str, float]:
    """Compare target and suspect state dicts with higher-is-more-stolen features."""

    t_state = target.state_dict()
    s_state = suspect.state_dict()
    common = {k for k in t_state if k in s_state and t_state[k].shape == s_state[k].shape}

    def select(predicate):
        return (
            _flatten_tensors({k: t_state[k] for k in common}, predicate),
            _flatten_tensors({k: s_state[k] for k in common}, predicate),
        )

    all_t, all_s = select(lambda _n, _v: True)
    conv_t, conv_s = select(lambda n, v: v.ndim == 4 or "conv" in n)
    bn_t, bn_s = select(lambda n, _v: "bn" in n or "running_" in n)
    fc_t, fc_s = select(lambda n, _v: n.startswith("fc."))

    return {
        "weight_cos_all": _cosine(all_t, all_s),
        "weight_l2sim_all": _normalized_l2_similarity(all_t, all_s),
        "weight_cos_conv": _cosine(conv_t, conv_s),
        "weight_cos_bn": _cosine(bn_t, bn_s),
        "weight_cos_fc": _cosine(fc_t, fc_s),
    }


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    loader,
    device: str | torch.device,
    max_samples: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect logits and labels from a loader."""

    model.to(device).eval()
    logits_out: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
    seen = 0
    for images, labels in loader:
        if max_samples is not None and seen >= max_samples:
            break
        if max_samples is not None and seen + images.shape[0] > max_samples:
            keep = max_samples - seen
            images = images[:keep]
            labels = labels[:keep]
        logits_out.append(model(images.to(device)).detach().cpu())
        labels_out.append(labels.detach().cpu())
        seen += int(images.shape[0])
    return torch.cat(logits_out, dim=0), torch.cat(labels_out, dim=0)


def _margin(logits: torch.Tensor) -> torch.Tensor:
    top2 = logits.topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def functional_features_from_logits(
    target_logits: torch.Tensor,
    suspect_logits: torch.Tensor,
    prefix: str = "clean",
) -> Dict[str, float]:
    """Compare output behavior. Higher values mean more target-like."""

    n = min(target_logits.shape[0], suspect_logits.shape[0])
    t = target_logits[:n].float()
    s = suspect_logits[:n].float()
    t_probs = F.softmax(t, dim=1)
    s_log_probs = F.log_softmax(s, dim=1)
    t_top1 = t.argmax(1)
    s_top1 = s.argmax(1)
    t_top5 = t.topk(5, dim=1).indices
    s_top5 = s.topk(5, dim=1).indices
    top5_overlap = (t_top5[:, :, None] == s_top5[:, None, :]).any(dim=2).float().mean(dim=1)
    cos = F.cosine_similarity(t, s, dim=1).mean()
    kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")
    margin_corr = torch.corrcoef(torch.stack([_margin(t), _margin(s)]))[0, 1]
    if not torch.isfinite(margin_corr):
        margin_corr = torch.tensor(0.0)
    return {
        f"{prefix}_logit_cos": float(cos.item()),
        f"{prefix}_kl_sim": float((1.0 / (1.0 + kl)).item()),
        f"{prefix}_top1_agreement": float((t_top1 == s_top1).float().mean().item()),
        f"{prefix}_top5_overlap": float(top5_overlap.mean().item()),
        f"{prefix}_margin_corr": float(margin_corr.item()),
    }


def functional_features(
    target: torch.nn.Module,
    suspect: torch.nn.Module,
    loader,
    device: str | torch.device,
    prefix: str = "clean",
    max_samples: int | None = None,
) -> Dict[str, float]:
    """Compute functional similarity on a probe loader."""

    target_logits, _ = collect_logits(target, loader, device, max_samples=max_samples)
    suspect_logits, _ = collect_logits(suspect, loader, device, max_samples=max_samples)
    return functional_features_from_logits(target_logits, suspect_logits, prefix=prefix)


def _pool_activation(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        x = x.mean(dim=(2, 3))
    return x.flatten(1).detach().cpu().float()


def _module_by_name(model: torch.nn.Module, name: str) -> torch.nn.Module:
    if name == "penultimate":
        return model.avgpool
    module = model
    for part in name.split("."):
        module = getattr(module, part)
    return module


@torch.no_grad()
def collect_activations(
    model: torch.nn.Module,
    loader,
    layers: Sequence[str],
    device: str | torch.device,
    max_samples: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Collect pooled activations for selected layer names."""

    model.to(device).eval()
    buffers: Dict[str, list[torch.Tensor]] = {layer: [] for layer in layers}
    handles = []

    def hook(layer_name: str):
        def _capture(_module, _inputs, output):
            buffers[layer_name].append(_pool_activation(output))

        return _capture

    for layer in layers:
        handles.append(_module_by_name(model, layer).register_forward_hook(hook(layer)))

    seen = 0
    try:
        for images, _labels in loader:
            if max_samples is not None and seen >= max_samples:
                break
            if max_samples is not None and seen + images.shape[0] > max_samples:
                images = images[: max_samples - seen]
            model(images.to(device))
            seen += int(images.shape[0])
    finally:
        for handle in handles:
            handle.remove()

    return {layer: torch.cat(chunks, dim=0) for layer, chunks in buffers.items()}


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Compute linear CKA on feature matrices."""

    n = min(x.shape[0], y.shape[0])
    x = x[:n].float()
    y = y[:n].float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    numerator = (xty * xty).sum()
    denom = torch.linalg.norm(x.T @ x) * torch.linalg.norm(y.T @ y)
    return float((numerator / denom.clamp_min(1e-12)).item())


def representation_features(
    target: torch.nn.Module,
    suspect: torch.nn.Module,
    loader,
    device: str | torch.device,
    layers: Sequence[str],
    max_samples: int | None = None,
) -> Dict[str, float]:
    """Compute CKA representation similarity for selected layers."""

    target_acts = collect_activations(target, loader, layers, device, max_samples=max_samples)
    suspect_acts = collect_activations(suspect, loader, layers, device, max_samples=max_samples)
    features = {
        f"cka_{layer}": linear_cka(target_acts[layer], suspect_acts[layer])
        for layer in layers
    }
    features["cka_mean"] = sum(features.values()) / max(len(features), 1)
    return features
