"""Explicitly instrumented diagnostics; never enabled in comparable timing trials."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .heads import PrototypeHead, distance_parts


def number(value: torch.Tensor | float) -> float | None:
    result = float(value.item()) if isinstance(value, torch.Tensor) else float(value)
    return result if math.isfinite(result) else None


def distribution(values: torch.Tensor) -> dict[str, float | None]:
    flat = values.detach().float().flatten()
    return {"min": number(flat.min()), "median": number(flat.median()),
            "mean": number(flat.mean()), "max": number(flat.max())}


class HeadDiagnostics:
    def __init__(self, model, limits: dict[str, float]):
        self.model = model
        self.limits = limits
        self.features = None
        self.previous = None
        self.pending = None
        self.handle = model.head.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        self.features = inputs[0].detach()

    def close(self):
        self.handle.remove()
        self.features = self.previous = self.pending = None

    @torch.no_grad()
    def before_update(self, scores, loss, step: int, optimizer_settings: dict[str, Any]) -> dict[str, Any]:
        if self.features is None:
            raise RuntimeError("Head diagnostic hook did not capture features")
        raw = self.model.head.weight.detach().float()
        self.previous = raw.clone()
        grad = self.model.head.weight.grad
        feature_norms = self.features.float().norm(dim=-1)
        raw_norms = raw.norm(dim=-1)
        finite = {"features": bool(torch.isfinite(self.features).all()),
                  "prototypes": bool(torch.isfinite(raw).all()),
                  "scores": bool(torch.isfinite(scores).all()),
                  "loss": bool(torch.isfinite(loss)),
                  "head_gradients": grad is not None and bool(torch.isfinite(grad).all()),
                  "feature_norms": bool(torch.isfinite(feature_norms).all()),
                  "prototype_norms": bool(torch.isfinite(raw_norms).all()),
                  "all_trainable_gradients": all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                                                 for parameter in self.model.parameters() if parameter.requires_grad and not (parameter is self.model.whiten.bias and step >= 75))}
        probabilities = scores.detach().float().softmax(-1)
        entropy = -(probabilities * scores.detach().float().log_softmax(-1)).sum(-1)
        norm_floor = float(self.limits["norm_floor"])
        row = {"step": step, "training_loss_sum": number(loss.detach()),
               "training_loss_per_example": number(loss.detach() / len(scores)),
               "feature_norms": distribution(feature_norms), "prototype_norms_before": distribution(raw_norms),
               "head_gradient_norm": number(grad.detach().float().norm()) if grad is not None else None,
               "prediction_entropy_nats": distribution(entropy), "finite": finite,
               "feature_floor_fraction": number((feature_norms <= norm_floor).float().mean()),
               "prototype_floor_count": int((raw_norms <= norm_floor).sum().item()),
               "optimizer": optimizer_settings, "alerts": []}
        if isinstance(self.model.head, PrototypeHead):
            distance, similarity = distance_parts(self.features, self.model.head.weight, self.model.head.spec)
            row["distances"] = distribution(distance)
            spec = self.model.head.spec
            protected = distance + spec.epsilon if spec.stabilization == "offset" else distance.clamp_min(spec.epsilon)
            row["offset_distances"] = distribution(protected)
            row["offset_distance_quantiles"] = [number(x) for x in protected.flatten().quantile(torch.tensor([.01,.1,.5,.9,.99], device=protected.device))]
            row["log_distance_std"] = number(protected.log().std())
            row["score_std"] = number(scores.detach().float().std())
            row["similarity_guard_fraction"] = (number(((similarity < -1) | (similarity > 1)).float().mean())
                                                  if similarity is not None else None)
            row["distance_below_epsilon_fraction"] = number((distance < self.model.head.spec.epsilon).float().mean())
        if not all(finite.values()):
            row["alerts"].append("nonfinite_or_missing_gradient_or_norm")
        if row["prototype_floor_count"]:
            row["alerts"].append("prototype_normalization_floor")
        if row["feature_floor_fraction"] is None or row["feature_floor_fraction"] > self.limits["max_feature_floor_fraction"]:
            row["alerts"].append("feature_normalization_floor")
        self.pending = row
        return row

    @torch.no_grad()
    def after_update(self) -> dict[str, Any]:
        if self.previous is None or self.pending is None:
            raise RuntimeError("before_update must precede after_update")
        current = self.model.head.weight.detach().float()
        before = self.previous
        floor = self.limits["norm_floor"]
        cosine = (F.normalize(before, dim=-1, eps=floor) * F.normalize(current, dim=-1, eps=floor)).sum(-1)
        # atan2 is more informative for small steps than acos near a rounded cosine=1.
        cross_norm = (F.normalize(current, dim=-1, eps=floor) - cosine.unsqueeze(-1) *
                      F.normalize(before, dim=-1, eps=floor)).norm(dim=-1)
        angles = torch.atan2(cross_norm, cosine.clamp(-1, 1))
        ratios = (current - before).norm(dim=-1) / before.norm(dim=-1).clamp_min(floor)
        row = self.pending
        current_norms = current.norm(dim=-1)
        row["prototype_norms_after"] = distribution(current_norms)
        row["prototype_floor_count_after"] = int((current_norms <= floor).sum().item())
        row["prototype_angular_displacement_radians"] = distribution(angles)
        row["prototype_update_to_norm_ratio"] = distribution(ratios)
        row["finite"]["post_update_prototypes"] = bool(torch.isfinite(current).all())
        row["finite"]["post_update_prototype_norms"] = bool(torch.isfinite(current_norms).all())
        if not row["finite"]["post_update_prototypes"] or not row["finite"]["post_update_prototype_norms"]:
            row["alerts"].append("nonfinite_post_update")
        if row["prototype_floor_count_after"]:
            row["alerts"].append("prototype_normalization_floor_after")
        if row["prototype_angular_displacement_radians"]["max"] is None or row["prototype_angular_displacement_radians"]["max"] > self.limits["max_angle_radians"]:
            row["alerts"].append("excessive_angular_update")
        if row["prototype_update_to_norm_ratio"]["max"] is None or row["prototype_update_to_norm_ratio"]["max"] > self.limits["max_update_to_norm_ratio"]:
            row["alerts"].append("excessive_update_to_norm_ratio")
        self.previous = self.pending = None
        return row
