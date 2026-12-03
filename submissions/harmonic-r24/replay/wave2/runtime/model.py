"""GPU-side adapter to the unchanged, SHA256-pinned Airbench source."""
from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .heads import PrototypeHead
from .storage import verify_baseline


@lru_cache(maxsize=4)
def load_baseline(root: Path):
    root = Path(root).resolve()
    verify_baseline(root)
    path = root / "Target/airbench94_muon.py"
    name = "_harmonic_swarm_pinned_airbench"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load immutable baseline {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # The original source captures sys.argv[0]. Make that capture the pinned source,
    # without running its __main__ block or depending on an interactive caller path.
    previous = sys.argv[0]
    try:
        sys.argv[0] = str(path)
        spec.loader.exec_module(module)
    finally:
        sys.argv[0] = previous
    return module


def build_model(root: Path, head_options: dict[str, Any] | None, *, probability_tta: bool = False):
    base = load_baseline(Path(root).resolve())
    verify_baseline(root)  # Recheck even when the import is cached.
    if head_options is None:
        if probability_tta:
            raise ValueError("Baseline control uses original raw-score TTA")
        return base.CifarNet()

    class CandidateNet(base.CifarNet):
        def __init__(self):
            super().__init__()
            # Replacement allocation must not perturb the shared CPU initialization stream.
            with torch.random.fork_rng(devices=[]):
                self.head = PrototypeHead(256, 10, head_options)
            self.probability_tta = probability_tta

        @torch.no_grad()
        def reset(self):
            # Exact-type traversal mirrors the baseline; custom head reset is explicit.
            for module in self.modules():
                if type(module) in (nn.Conv2d, base.Conv, base.BatchNorm, nn.Linear):
                    module.reset_parameters()
            self.head.reset_parameters()

        def forward(self, x, whiten_bias_grad=True):
            bias = self.whiten.bias
            x = F.conv2d(x, self.whiten.weight, bias if whiten_bias_grad else bias.detach())
            x = self.layers(x)
            features = x.view(len(x), -1)
            scores = self.head(features)  # No legacy /256 on harmonic log scores.
            if not self.training and self.probability_tta:
                return scores.softmax(-1)
            return scores

    return CandidateNet()
