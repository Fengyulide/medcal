"""报告测试样本配对重采样结果和高置信度误判。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from medcal.metrics import aurc, expected_calibration_error, nll


def prediction_metrics(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """计算给定样本的校准指标和选择性风险。"""
    ece, _ = expected_calibration_error(probs, labels, n_bins=15)
    return np.array([ece, nll(probs, labels), aurc(probs, labels)])


def compare(
    baseline: np.ndarray, candidate: np.ndarray, labels: np.ndarray, draws: int
) -> list[tuple[str, float, float, float]]:
    """用配对 Bootstrap 估计候选模型减去基线模型的指标差值区间。"""
    if draws < 2:
        raise ValueError("At least two bootstrap draws are required")
    rng = np.random.default_rng(2026)
    observed = prediction_metrics(candidate, labels) - prediction_metrics(
        baseline, labels
    )
    differences = np.empty((draws, len(observed)))
    for i in range(draws):
        indices = rng.integers(len(labels), size=len(labels))
        sampled_labels = labels[indices]
        differences[i] = prediction_metrics(
            candidate[indices], sampled_labels
        ) - prediction_metrics(baseline[indices], sampled_labels)
    low, high = np.quantile(differences, [0.025, 0.975], axis=0)
    return list(zip(("ece", "nll", "aurc"), observed, low, high, strict=True))


def high_confidence_errors(
    probs: np.ndarray, labels: np.ndarray, limit: int = 10
) -> list[tuple[int, int, int, float]]:
    """对误判按置信度排序，保留其在数据划分中的索引。"""
    predicted = probs.argmax(axis=1)
    scores = probs.max(axis=1)
    errors = np.flatnonzero(predicted != labels)
    indices = errors[np.argsort(-scores[errors], kind="stable")[:limit]]
    return [
        (int(i), int(labels[i]), int(predicted[i]), float(scores[i])) for i in indices
    ]


def main() -> None:
    """分析评估脚本已导出的配对预测。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    with np.load(args.baseline) as baseline, np.load(args.candidate) as candidate:
        labels = baseline["labels"]
        baseline_raw = baseline["probs_raw"]
        candidate_raw = candidate["probs_raw"]
        if not np.array_equal(labels, candidate["labels"]):
            raise ValueError("Prediction files must share the same ordered labels")
        if baseline_raw.shape != candidate_raw.shape:
            raise ValueError("Prediction files must have matching probability shapes")
        results = compare(baseline_raw, candidate_raw, labels, args.draws)
        errors = high_confidence_errors(candidate_raw, labels)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "paired_bootstrap.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "candidate_minus_baseline", "ci95_low", "ci95_high"])
        writer.writerows(results)
    with (args.out / "high_confidence_errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["split_index", "true_label", "predicted_label", "confidence"])
        writer.writerows(errors)


if __name__ == "__main__":
    main()
