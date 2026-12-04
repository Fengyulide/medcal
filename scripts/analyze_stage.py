"""Analyze the frozen PneumoniaMNIST matrix without retraining or refitting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from analyze_predictions import compare

from medcal.config import load_config
from medcal.metrics import aurc, compute_metrics
from medcal.models import build_model

RUNS = Path("results/raw")
OUTPUT = Path("results/tables/analysis")
METHODS = ("ce", "focal", "bsce", "bsce_nodetach")


def write_rows(name: str, rows: list[dict]) -> None:
    """Write one reproducible analysis table."""
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def corruption_inputs(images: torch.Tensor, mean: float, std: float) -> dict:
    """Apply deterministic pixel-space perturbations before normalization."""
    generator = torch.Generator().manual_seed(2026)
    noise = torch.randn(images.shape, generator=generator)
    inputs = {"clean": images}
    for level in (1, 2, 3):
        inputs[f"noise_{level}"] = (images + noise * (0.04 * level)).clamp(0, 1)
        kernel = 2 * level + 1
        padded = F.pad(images, (level,) * 4, mode="reflect")
        inputs[f"blur_{level}"] = F.avg_pool2d(padded, kernel, stride=1)
        inputs[f"contrast_{level}"] = 0.5 + (images - 0.5) * (1 - 0.2 * level)
    return {name: (value - mean) / std for name, value in inputs.items()}


def error_rows(probs: np.ndarray, labels: np.ndarray, **run: object) -> list[dict]:
    """Count all errors and confidence >= .90 errors by true class."""
    wrong = probs.argmax(axis=1) != labels
    confident_wrong = wrong & (probs.max(axis=1) >= 0.90)
    return [
        dict(
            run,
            label=label,
            samples=int(mask.sum()),
            errors=int(wrong[mask].sum()),
            high_confidence_errors=int(confident_wrong[mask].sum()),
        )
        for label in (0, 1)
        for mask in (labels == label,)
    ]


@torch.inference_mode()
def benchmark(model: torch.nn.Module, image: torch.Tensor) -> dict:
    """Time 200 FP32 CUDA forwards after 100 warmups, excluding transfers."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(200)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
    for _ in range(100):
        model(image)
    torch.cuda.synchronize()
    for start, end in zip(starts, ends, strict=True):
        start.record()
        model(image)
        end.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)]
    return dict(
        gpu=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in model.parameters()),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        warmup=100,
        repeats=200,
    )


@torch.inference_mode()
def main() -> None:
    """Export test error counts, ablation intervals, stress tests, and latency."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path("data/splits/pneumonia.json").read_text(encoding="utf-8"))
    with np.load("data/raw/pneumoniamnist_64.npz") as raw:
        labels = raw["test_labels"].reshape(-1)
        images = torch.from_numpy(raw["test_images"]).float().unsqueeze(1) / 255
    inputs = corruption_inputs(images, **split["normalize"])
    error_table, ablation_table, shift_table, latency_table = [], [], [], []
    for seed in range(3):
        saved_raw = {}
        for method in METHODS:
            run = RUNS / f"pneumonia_{method}_s{seed}"
            tag = dict(method=method, seed=seed)
            with np.load(run / "scored_predictions_test.npz") as scored:
                np.testing.assert_array_equal(labels, scored["labels"])
                for variant in ("raw", "scaled"):
                    probs = scored[f"probs_{variant}"]
                    error_table.extend(
                        error_rows(probs, labels, **tag, variant=variant)
                    )
                saved_raw[method] = scored["probs_raw"]
            config = load_config(run / "config.yaml")
            model = build_model(config["model"]["name"]).cuda().eval()
            model.load_state_dict(
                torch.load(run / "model.pt", map_location="cuda", weights_only=True)
            )
            temperature = json.loads(
                (run / "calibration.json").read_text(encoding="utf-8")
            )["temperature"]
            latency_table.append(
                dict(tag, **benchmark(model, torch.zeros_like(images[:1]).cuda()))
            )
            for condition, batch in inputs.items():
                logits = torch.cat(
                    [model(part.cuda()).cpu() for part in batch.split(128)]
                ).double()
                for variant, value in (("raw", 1.0), ("scaled", temperature)):
                    probs = (logits / value).softmax(1).numpy()
                    if condition == "clean" and variant == "raw":
                        np.testing.assert_allclose(probs, saved_raw[method], atol=3e-5)
                    metrics = compute_metrics(probs, labels)
                    shift_table.append(
                        dict(
                            tag,
                            condition=condition,
                            variant=variant,
                            aurc=aurc(probs, labels),
                            **{
                                key: metrics[key]
                                for key in ("accuracy", "auroc", "nll", "brier", "ece")
                            },
                        )
                    )
        for metric, delta, low, high in compare(
            saved_raw["bsce_nodetach"], saved_raw["bsce"], labels, 1000
        ):
            ablation_table.append(
                dict(
                    seed=seed,
                    metric=metric,
                    detach_minus_no_detach=delta,
                    ci95_low=low,
                    ci95_high=high,
                )
            )
    write_rows("errors_by_class.csv", error_table)
    write_rows("detach_bootstrap.csv", ablation_table)
    write_rows("stress_test.csv", shift_table)
    write_rows("latency.csv", latency_table)


if __name__ == "__main__":
    main()
