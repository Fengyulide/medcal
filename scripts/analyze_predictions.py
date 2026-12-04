"""Report paired test-sample uncertainty and high-confidence model errors."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from medcal.metrics import aurc, expected_calibration_error, nll


def prediction_metrics(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Score calibration and selective risk for a fixed sample."""
    ece, _ = expected_calibration_error(probs, labels, n_bins=15)
    return np.array([ece, nll(probs, labels), aurc(probs, labels)])


def compare(
    baseline: np.ndarray, candidate: np.ndarray, labels: np.ndarray, draws: int
) -> list[tuple[str, float, float, float]]:
    """Bootstrap paired candidate-minus-baseline metric differences."""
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
    """Rank incorrect predictions by confidence and keep their split indices."""
    predicted = probs.argmax(axis=1)
    scores = probs.max(axis=1)
    errors = np.flatnonzero(predicted != labels)
    indices = errors[np.argsort(-scores[errors], kind="stable")[:limit]]
    return [
        (int(i), int(labels[i]), int(predicted[i]), float(scores[i])) for i in indices
    ]


def main() -> None:
    """Analyze paired predictions previously exported by the evaluator."""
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
