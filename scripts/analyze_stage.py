"""使用固定模型和校准参数分析 PneumoniaMNIST 实验矩阵。"""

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
    """写出一张分析结果表。"""
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def corruption_inputs(images: torch.Tensor, mean: float, std: float) -> dict:
    """在归一化前施加确定性的像素扰动。"""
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
    """按真实类别统计全部误判及置信度至少为 0.90 的误判。"""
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
    """预热 100 次后计量 200 次 CUDA FP32 前向的耗时，排除数据传输。"""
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
    """导出测试误判计数、消融置信区间、压力测试与推理延迟。"""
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
