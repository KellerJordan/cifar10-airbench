"""GPU-only training adapter. NEVER imported by preflight or metadata commands."""
from __future__ import annotations

import hashlib
from io import BytesIO
from math import ceil
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import RNG_POLICY
from .diagnostics import HeadDiagnostics
from .model import load_baseline
from .storage import append_jsonl, atomic_bytes, atomic_json



class NumericalFailure(RuntimeError):
    pass


def domain_seed(seed: int, domain: str) -> int:
    payload = f"harmonic-swarm-seed-v1:{seed}:{domain}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def build_optimizers(model, config: dict[str, Any], base):
    head_lr = config["head_lr"]
    if not isinstance(head_lr, (int, float)) or isinstance(head_lr, bool) or head_lr <= 0:
        raise ValueError("Training requires a resolved positive numeric head LR")
    wd = 2e-6 * config["training"]["batch_size"]
    bias_lr = .053
    filters = [p for p in model.parameters() if len(p.shape) == 4 and p.requires_grad]
    biases = [p for name, p in model.named_parameters() if "norm" in name and p.requires_grad]
    groups = [dict(params=[model.whiten.bias], lr=bias_lr, weight_decay=wd / bias_lr),
              dict(params=biases, lr=bias_lr, weight_decay=wd / bias_lr),
              dict(params=[model.head.weight], lr=head_lr,
                   weight_decay=0 if config["training"]["head_decay"] == "zero" else wd / head_lr)]
    sgd = torch.optim.SGD(groups, momentum=.85, nesterov=True, fused=True)
    muon = base.Muon(filters, lr=.24, momentum=.6, nesterov=True)
    assigned = [p for optimizer in (sgd, muon) for group in optimizer.param_groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(assigned) != len({id(p) for p in assigned}) or {id(p) for p in assigned} != expected:
        raise ValueError("Optimizer routing must cover every trainable parameter exactly once")
    if not any(p is model.head.weight for p in sgd.param_groups[2]["params"]):
        raise ValueError("Prototype/head parameter was not routed to SGD")
    for optimizer in (sgd, muon):
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
    return sgd, muon


def apply_schedule(sgd, muon, step: int, total: int, whiten_steps: int, warmup_steps: int) -> None:
    # Preserve the source's detached-whitening group expression even after it goes negative.
    sgd.param_groups[0]["lr"] = sgd.param_groups[0]["initial_lr"] * (1 - step / whiten_steps)
    for group in sgd.param_groups[1:] + muon.param_groups:
        group["lr"] = group["initial_lr"] * (1 - step / total)
    if warmup_steps:
        sgd.param_groups[2]["lr"] *= min((step + 1) / warmup_steps, 1)


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    buffer = BytesIO()
    torch.save(payload, buffer)
    atomic_bytes(path, buffer.getvalue())


def run_trial(root: Path, model, config: dict[str, Any], data_dir: Path, seed: int,
              phase: str, attempt_dir: Path, *, warmup: bool = False,
              save_checkpoint: bool = False) -> dict[str, Any]:
    """One fresh full run, or a clearly noncomparable training-only diagnostic prefix.

    The worker supervises this call with external deadlines. Compiled model lifetime
    belongs to the worker; optimizer and loader lifetime belongs to this one trial.
    """
    if phase not in {"diagnostic", "benchmark"} or (warmup and phase != "benchmark"):
        raise ValueError("Unsupported trial phase")
    for filename in ("train.pt", "test.pt"):
        if not (data_dir / filename).is_file():
            raise ValueError("Data must be explicitly staged and verified; automatic downloads are forbidden")
    attempt_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    base = load_baseline(root)
    config_train = config["training"]
    set_seed(domain_seed(seed, "initialization"))
    train_loader = base.CifarLoader(str(data_dir), train=True, batch_size=config_train["batch_size"],
                                    aug=dict(flip=True, translate=2))
    test_loader = (base.CifarLoader(str(data_dir), train=False, batch_size=2000)
                   if phase == "benchmark" else None)
    if len(train_loader.images) != 50000 or train_loader.images.shape[1:] != (3, 32, 32):
        raise ValueError("Dataset cardinality/shape does not match the audited benchmark")
    if test_loader is not None and (len(test_loader.images) != 10000 or test_loader.images.shape[1:] != (3, 32, 32)):
        raise ValueError("Test data do not match the audited benchmark")
    if warmup:
        train_loader.labels = torch.randint(0, 10, (len(train_loader.labels),), device=train_loader.labels.device)
    total_steps = ceil(config_train["epochs"] * len(train_loader))
    whiten_steps = ceil(config_train["whiten_bias_epochs"] * len(train_loader))
    if total_steps != 200 or whiten_steps != 75:
        raise ValueError("The selected fixed-budget registry requires exactly 200/75 steps")
    sgd, muon = build_optimizers(model, config, base)
    model.zero_grad(set_to_none=True)
    model.reset()
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    components = {"timed_whitening_seconds": 0., "timed_training_seconds": 0., "timed_final_tta_seconds": 0.}

    def stop_segment(key):
        ender.record()
        torch.cuda.synchronize()
        components[key] += starter.elapsed_time(ender) * 1e-3

    starter.record()
    images = train_loader.normalize(train_loader.images[:5000])
    model.init_whiten(images)
    stop_segment("timed_whitening_seconds")
    diagnostics = (HeadDiagnostics(model, config["diagnostics"]["limits"])
                   if phase == "diagnostic" else None)
    limit = config["diagnostics"]["steps"] if diagnostics else total_steps
    rows, epoch_rows, data_signatures = [], [], []
    step = 0
    last_loss = None
    try:
        for epoch in range(ceil(total_steps / len(train_loader))):
            # Source loader completes all epoch random draws before its first yield.
            # Explicit epoch reseeding isolates it from model/compile RNG consumption.
            loader_seed = domain_seed(seed, f"loader_epoch:{epoch}")
            set_seed(loader_seed)
            starter.record()
            model.train()
            for inputs, labels in train_loader:
                signature = None
                if diagnostics:
                    signature = {"epoch": epoch, "step": step, "loader_seed": loader_seed,
                                 "cuda_rng_hash": tensor_hash(torch.cuda.get_rng_state()),
                                 "input_probe_hash": tensor_hash(inputs[:8]), "labels_hash": tensor_hash(labels)}
                    data_signatures.append(signature)
                outputs = model(inputs, whiten_bias_grad=(step < whiten_steps))
                loss = F.cross_entropy(outputs, labels, label_smoothing=config_train["label_smoothing"], reduction="sum")
                loss.backward()
                apply_schedule(sgd, muon, step, total_steps, whiten_steps, config_train["head_warmup_steps"])
                if diagnostics:
                    settings = {"head_lr": sgd.param_groups[2]["lr"],
                                "head_initial_lr": sgd.param_groups[2]["initial_lr"],
                                "head_weight_decay": sgd.param_groups[2]["weight_decay"],
                                "head_optimizer": "fused_SGD", "head_momentum": .85, "head_nesterov": True,
                                "backbone_muon_lr": muon.param_groups[0]["lr"], "backbone_muon_momentum": .6,
                                "whiten_bias_lr": sgd.param_groups[0]["lr"]}
                    row = diagnostics.before_update(outputs, loss, step, settings)
                    row["data_signature"] = signature
                    if row["alerts"]:
                        row["update_not_applied"] = True
                        append_jsonl(attempt_dir / "diagnostics.jsonl", row)
                        raise NumericalFailure("Diagnostic pre-update gate: " + ",".join(row["alerts"]))
                sgd.step()
                muon.step()
                if diagnostics:
                    row = diagnostics.after_update()
                    rows.append(row)
                    append_jsonl(attempt_dir / "diagnostics.jsonl", row)
                    if row["alerts"]:
                        raise NumericalFailure("Diagnostic update gate: " + ",".join(row["alerts"]))
                model.zero_grad(set_to_none=True)
                last_loss = loss.detach()
                step += 1
                if step >= limit:
                    break
            stop_segment("timed_training_seconds")
            last_loss_value = float(last_loss.item())
            if not np.isfinite(last_loss_value):
                if hasattr(model.head, "spec"):
                    raise NumericalFailure("Nonfinite last-batch training loss")
                # Native CE can have an overflowing FP16 smoothing sum while its
                # backward gradients remain finite. Original Airbench does not abort.
                last_loss_value = None
            train_accuracy = float((outputs.detach().argmax(1) == labels).float().mean().item())
            # Exactly the original excluded per-epoch basic test evaluation in benchmark mode.
            val_accuracy = base.evaluate(model, test_loader, tta_level=0) if test_loader is not None else None
            epoch_row = {"epoch": epoch + 1, "step": step, "training_loss_sum_last_batch": last_loss_value,
                         "training_accuracy_last_batch": train_accuracy, "single_view_accuracy": val_accuracy}
            epoch_rows.append(epoch_row)
            append_jsonl(attempt_dir / "epochs.jsonl", epoch_row)
            print(__import__("json").dumps({"event": "epoch", **epoch_row}), flush=True)
            if step >= limit:
                break
        tta_accuracy = None
        if phase == "benchmark":
            starter.record()
            tta_accuracy = base.evaluate(model, test_loader, tta_level=2)
            stop_segment("timed_final_tta_seconds")
            if not 0 <= tta_accuracy <= 1:
                raise NumericalFailure("Invalid/nonfinite final TTA accuracy")
            if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
                raise NumericalFailure("Nonfinite final model parameters")
        diagnostic_summary = None
        if diagnostics:
            angles = [row["prototype_angular_displacement_radians"]["median"] for row in rows]
            meaningful = bool(np.median(angles) >= config["diagnostics"]["limits"]["min_median_angle_radians"])
            diagnostic_summary = {"completed_steps": step, "safety_passed": True,
                                  "non_negligible_movement": meaningful,
                                  "median_angular_step_radians": float(np.median(angles)),
                                  "initial_score_std": rows[0].get("score_std"),
                                  "initial_entropy_mean": rows[0]["prediction_entropy_nats"]["mean"],
                                  "max_angular_step_radians": max(row["prototype_angular_displacement_radians"]["max"] for row in rows),
                                  "gates_are_operational_not_a_stability_proof": True}
        checkpoint_path = None
        if save_checkpoint and phase == "benchmark" and not warmup:
            checkpoint_path = "weights.pt"
            save_checkpoint_atomic(attempt_dir / checkpoint_path,
                                   {"model": model.state_dict(), "seed": seed, "config": config})
        result = {"phase": phase, "seed": seed, "completed_steps": step, "warmup": warmup,
                  "tta_accuracy": tta_accuracy, "single_view_accuracy": epoch_rows[-1]["single_view_accuracy"],
                  "training_loss_sum_last_batch": float(last_loss.item()) if np.isfinite(float(last_loss.item())) else None,
                  **components, "scored_seconds": sum(components.values()) if phase == "benchmark" else None,
                  "timing_comparable": phase == "benchmark" and not warmup,
                  "rng_policy": RNG_POLICY, "initialization_seed": domain_seed(seed, "initialization"),
                  "loader_epoch_seeds": [domain_seed(seed, f"loader_epoch:{epoch}") for epoch in range(ceil(step / len(train_loader)))],
                  "data_signatures": data_signatures, "diagnostic_summary": diagnostic_summary,
                  "model_checkpoint": checkpoint_path, "wall_seconds": time.monotonic() - started}
        atomic_json(attempt_dir / "metrics.json", result)
        return result
    finally:
        if diagnostics:
            diagnostics.close()
        model.zero_grad(set_to_none=True)
