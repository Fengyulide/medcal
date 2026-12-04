"""Fit temperature on calibration data and score a frozen checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from medcal.config import load_config
from medcal.data import build_dataloaders
from medcal.metrics import aurc, compute_metrics, risk_coverage
from medcal.models import build_model
from medcal.train import predict_logits

COVERAGES = (0.8, 0.9, 1.0)


def fit_temperature(logits: Tensor, labels: Tensor) -> float:
    """Minimize calibration NLL over bounded positive inverse temperatures."""
    logits = logits.detach().double().numpy()
    targets = labels.numpy()
    # NLL is convex in inverse temperature. Bisect its derivative.
    lower, upper = 0.01, 100.0
    true_logits = logits[np.arange(len(targets)), targets]
    for _ in range(50):
        scale = (lower + upper) / 2
        scaled = scale * logits
        weights = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        probs = weights / weights.sum(axis=1, keepdims=True)
        derivative = ((probs * logits).sum(axis=1) - true_logits).mean()
        if derivative > 0:
            upper = scale
        else:
            lower = scale
    return 2 / (lower + upper)


def _predict_run(run_dir: Path, split: str) -> tuple[Tensor, Tensor, int]:
    config = load_config(run_dir / "config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_dataloaders(config, (split,))[split]
    model = build_model(
        name=config["model"]["name"], num_classes=config["data"]["num_classes"]
    ).to(device)
    model.load_state_dict(
        torch.load(run_dir / "model.pt", map_location=device, weights_only=True)
    )
    logits, labels = predict_logits(model, loader, device)
    return logits, labels, int(config["evaluation"]["num_bins"])


def calibrate_run(run_dir: Path) -> Path:
    """Fit temperature and confidence thresholds with calibration labels only."""
    logits, labels, _ = _predict_run(run_dir, "calib")
    temperature = fit_temperature(logits, labels)
    thresholds = {}
    for name, scale in (("raw", 1.0), ("scaled", temperature)):
        scores = (logits.double() / scale).softmax(dim=1).amax(dim=1)
        ordered = np.sort(scores.numpy())[::-1]
        thresholds[name] = {
            str(coverage): float(ordered[int(np.ceil(coverage * len(ordered))) - 1])
            for coverage in COVERAGES[:-1]
        }
    path = run_dir / "calibration.json"
    payload = {
        "fit_split": "calib",
        "temperature": temperature,
        "nll_raw": F.cross_entropy(logits, labels).item(),
        "nll_scaled": F.cross_entropy(logits / temperature, labels).item(),
        "thresholds": thresholds,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def evaluate_run(run_dir: Path, split: str) -> Path:
    """Report ranked selective risk and the realized risk at frozen thresholds."""
    if split not in {"val", "test"}:
        raise ValueError(f"Invalid evaluation split: {split}")
    calibration = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    if calibration["fit_split"] != "calib":
        raise ValueError("Temperature and thresholds must be fitted on calib")
    logits, labels, bins = _predict_run(run_dir, split)
    raw_labels = labels.numpy()
    result = {}
    arrays = {"logits": logits.numpy(), "labels": raw_labels}
    for name, temperature in (("raw", 1.0), ("scaled", calibration["temperature"])):
        probs = (logits.double() / temperature).softmax(dim=1).numpy()
        coverage, risk = risk_coverage(probs, raw_labels)
        metrics = compute_metrics(probs, raw_labels, n_bins=bins)
        metrics["aurc"] = aurc(probs, raw_labels)
        metrics["risk_at_coverage"] = {
            str(target): float(risk[np.searchsorted(coverage, target)])
            for target in COVERAGES
        }
        decisions = {}
        for target, threshold in calibration["thresholds"][name].items():
            accepted = probs.max(axis=1) >= threshold
            errors = probs.argmax(axis=1) != raw_labels
            decisions[target] = {
                "coverage": float(accepted.mean()),
                "risk": float(errors[accepted].mean()) if accepted.any() else None,
            }
        metrics["calib_threshold_results"] = decisions
        result[name] = metrics
        arrays.update({f"probs_{name}": probs, f"risk_{name}": risk})
    arrays["coverage"] = coverage
    np.savez_compressed(run_dir / f"scored_predictions_{split}.npz", **arrays)
    path = run_dir / f"evaluation_{split}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path
