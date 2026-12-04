from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn, optim
from torch.amp import GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from medcal.config import load_config
from medcal.data import build_dataloaders
from medcal.losses import build_loss
from medcal.metrics import compute_metrics
from medcal.models import build_model
from medcal.utils import get_env_info, get_git_commit, seed_everything


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: Callable[[Tensor, Tensor], Tensor],
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: GradScaler | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, targets)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * targets.size(0)
        total_samples += targets.size(0)
    return total_loss / total_samples


@torch.no_grad()
def predict_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[Tensor, Tensor]:
    model.eval()
    logits_batches = []
    labels = []
    for images, targets in loader:
        logits = model(images.to(device, non_blocking=True))
        logits_batches.append(logits.float().cpu())
        labels.append(targets)
    return torch.cat(logits_batches), torch.cat(labels)


def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[Tensor, Tensor]:
    logits, labels = predict_logits(model, loader, device)
    return logits.softmax(dim=1), labels


def cross_entropy_from_probs(probs: Tensor, labels: Tensor) -> float:
    return float(F.nll_loss(probs.clamp_min(1e-12).log(), labels))


def _write_metadata(config: dict, run_dir: Path) -> None:
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
    env_lines = [f"{key}: {value}" for key, value in get_env_info().items()]
    (run_dir / "env.txt").write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(
        get_git_commit(short=False) + "\n", encoding="utf-8"
    )


def run_training(config_path: str | Path, seed: int) -> Path:
    config = load_config(config_path)
    config["experiment"]["seed"] = seed
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(config["experiment"]["output_dir"]) / (
        f"{config['experiment']['name']}_s{seed}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_metadata(config, run_dir)

    loaders = build_dataloaders(config)
    model = build_model(
        name=config["model"]["name"],
        in_channels=1,
        num_classes=int(config["data"]["num_classes"]),
    ).to(device)

    criterion = build_loss(config["loss"]["name"], config["loss"].get("params"))
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    epochs = int(config["training"]["epochs"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = bool(config["training"].get("amp", False)) and device.type == "cuda"
    scaler = GradScaler("cuda") if use_amp else None

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    with (run_dir / "train_log.jsonl").open("w", encoding="utf-8") as log_handle:
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            train_loss = train_one_epoch(
                model, loaders["train"], criterion, optimizer, device, scaler
            )
            scheduler.step()
            probs, labels = predict(model, loaders["val"], device)
            record = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "val_ce_loss": cross_entropy_from_probs(probs, labels),
                "val_accuracy": float((probs.argmax(dim=1) == labels).float().mean()),
                "seconds": time.perf_counter() - epoch_start,
            }
            log_handle.write(json.dumps(record) + "\n")
            log_handle.flush()

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else 0.0
    )

    torch.save(model.state_dict(), run_dir / "model.pt")
    probs, labels = predict(model, loaders["val"], device)
    metrics = compute_metrics(
        probs.numpy(),
        labels.numpy(),
        n_bins=int(config["evaluation"]["num_bins"]),
    )
    metrics["ce_loss"] = cross_entropy_from_probs(probs, labels)
    (run_dir / "metrics_val.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    np.savez(
        run_dir / "predictions_val.npz",
        probs=probs.numpy(),
        labels=labels.numpy(),
    )
    timing = {"train_seconds": train_seconds, "peak_memory_mb": peak_memory_mb}
    (run_dir / "timing.json").write_text(
        json.dumps(timing, indent=2) + "\n", encoding="utf-8"
    )
    return run_dir
