"""Explicit harmonic score conventions. Imported only by GPU-side commands/tests.

No inverse powers/probability tensors are materialized in the training reference.
The FP64 path exists for later numerical validation, not performance runs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class HeadSpec:
    family: str = "harmonic"
    distance: str = "cosine"
    exponent: float = 1.0
    epsilon: float = 1e-4
    norm_floor: float = 1e-8
    stabilization: str = "offset"
    precision: str = "fp32"
    initialization: str = "baseline_global_std"
    softmax_scale: float = 1.0

    def __post_init__(self):
        for key in ("exponent", "epsilon", "norm_floor", "softmax_scale"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Head {key} must be finite and positive")
        allowed = {"family": {"harmonic", "angular_softmax"},
                   "distance": {"cosine", "squared_euclidean"},
                   "stabilization": {"offset", "floor"},
                   "precision": {"fp32", "mixed_matmul"},
                   "initialization": {"baseline_global_std", "equal_rms_radius"}}
        for key, choices in allowed.items():
            if getattr(self, key) not in choices:
                raise ValueError(f"Unsupported head {key}: {getattr(self, key)!r}")
        if self.family == "angular_softmax" and self.distance != "cosine":
            raise ValueError("The explanatory angular-softmax control requires cosine geometry")
        if self.distance != "cosine" and self.precision != "fp32":
            raise ValueError("Lower-precision radial distance is not implemented/eligible")


def distance_parts(features: torch.Tensor, prototypes: torch.Tensor,
                   spec: HeadSpec) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return guarded distance and pre-guard similarity (for diagnostic activation counts)."""
    compute_dtype = torch.float64 if features.dtype == prototypes.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=features.device.type, enabled=False):
        h, w = features.to(compute_dtype), prototypes.to(compute_dtype)
        if spec.distance == "cosine":
            u = F.normalize(h, dim=-1, eps=spec.norm_floor)
            v = F.normalize(w, dim=-1, eps=spec.norm_floor)
            if spec.precision == "mixed_matmul":
                # Deliberately quantized similarity: later FP32 cast cannot recover lost bits.
                similarity = F.linear(u.half(), v.half()).to(compute_dtype)
            else:
                similarity = F.linear(u, v)
            return 1.0 - similarity, similarity
        # This branch is explicitly squared radial Euclidean, not unsquared L2.
        squared = h.square().sum(-1, keepdim=True) + w.square().sum(-1).unsqueeze(0) - 2 * F.linear(h, w)
        return squared.clamp_min(0), None


def harmonic_scores(features: torch.Tensor, prototypes: torch.Tensor, spec: HeadSpec) -> torch.Tensor:
    distance, _ = distance_parts(features, prototypes, spec)
    if spec.family == "angular_softmax":
        return spec.softmax_scale * (1 - distance)
    protected = distance + spec.epsilon if spec.stabilization == "offset" else distance.clamp_min(spec.epsilon)
    return -spec.exponent * protected.log()


def smoothed_sum_loss(scores: torch.Tensor, targets: torch.Tensor, smoothing: float = .2) -> torch.Tensor:
    # Native CE exactly implements q=(1-alpha)*one_hot+alpha/K and log-sum-exp.
    return F.cross_entropy(scores, targets, label_smoothing=smoothing, reduction="sum")


class PrototypeHead(nn.Module):
    """Stored raw parameters are NOT unit-normalized/retracted by the forward pass."""
    def __init__(self, in_features: int, out_features: int, options: dict[str, Any]):
        super().__init__()
        self.spec = HeadSpec(**options)
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        # Match baseline FP16 Linear.reset_parameters RNG draw and global-STD scaling.
        # Store the result in FP32 before any harmonic arithmetic. No trained state survives.
        initial = torch.empty(self.weight.shape, device=self.weight.device, dtype=torch.float16)
        nn.init.kaiming_uniform_(initial, a=math.sqrt(5))
        initial.mul_(1 / initial.std())
        raw = initial.float()
        if self.spec.initialization == "equal_rms_radius":
            radius = raw.square().sum(-1).mean().sqrt()
            raw = F.normalize(raw, dim=-1, eps=self.spec.norm_floor) * radius
        self.weight.copy_(raw.to(self.weight.dtype))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return harmonic_scores(features, self.weight, self.spec)
