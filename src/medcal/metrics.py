from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import f1_score, roc_auc_score

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _as_arrays(probs: ArrayLike, labels: ArrayLike) -> tuple[FloatArray, IntArray]:
    probs_array = np.asarray(probs, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.int64)
    if probs_array.ndim != 2:
        raise ValueError(f"probs must be 2D, got shape={probs_array.shape}")
    if labels_array.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape={labels_array.shape}")
    if probs_array.shape[0] != labels_array.shape[0]:
        raise ValueError("probs and labels must have the same number of samples")
    return probs_array, labels_array


def accuracy(probs: ArrayLike, labels: ArrayLike) -> float:
    """Top-1 accuracy."""
    probs_array, labels_array = _as_arrays(probs, labels)
    predictions = probs_array.argmax(axis=1)
    return float((predictions == labels_array).mean())


def macro_f1(probs: ArrayLike, labels: ArrayLike) -> float:
    """Macro-averaged F1 score."""
    probs_array, labels_array = _as_arrays(probs, labels)
    predictions = probs_array.argmax(axis=1)
    return float(f1_score(labels_array, predictions, average="macro"))


def nll(probs: ArrayLike, labels: ArrayLike, eps: float = 1e-12) -> float:
    """Negative log-likelihood of the true class."""
    probs_array, labels_array = _as_arrays(probs, labels)
    true_probs = probs_array[np.arange(labels_array.size), labels_array]
    return float(-np.log(np.clip(true_probs, eps, 1.0)).mean())


def brier_score(probs: ArrayLike, labels: ArrayLike) -> float:
    """Multiclass Brier score."""
    probs_array, labels_array = _as_arrays(probs, labels)
    onehot = np.zeros_like(probs_array)
    onehot[np.arange(labels_array.size), labels_array] = 1.0
    return float(np.mean(np.sum((probs_array - onehot) ** 2, axis=1)))


def auroc(probs: ArrayLike, labels: ArrayLike) -> float:
    """AUROC for binary data; macro one-vs-rest AUROC for multiclass data."""
    probs_array, labels_array = _as_arrays(probs, labels)
    if probs_array.shape[1] == 2:
        return float(roc_auc_score(labels_array, probs_array[:, 1]))
    return float(
        roc_auc_score(
            labels_array,
            probs_array,
            multi_class="ovr",
            average="macro",
        )
    )


def expected_calibration_error(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
) -> tuple[float, list[int]]:
    """Equal-width ECE and the sample count in every bin.

    The bins are ``(bins[i], bins[i + 1]]``. For binary classification the
    maximum probability is at least 0.5, so most low-confidence bins are empty;
    callers must report ``bin_counts`` alongside the ECE value.
    """
    probs_array, labels_array = _as_arrays(probs, labels)
    confidence = probs_array.max(axis=1)
    predictions = probs_array.argmax(axis=1)
    correct = (predictions == labels_array).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_value = 0.0
    counts: list[int] = []
    for index in range(n_bins):
        mask = (confidence > bin_edges[index]) & (confidence <= bin_edges[index + 1])
        bin_count = int(mask.sum())
        counts.append(bin_count)
        if bin_count:
            gap = abs(correct[mask].mean() - confidence[mask].mean())
            ece_value += (bin_count / correct.size) * gap
    return float(ece_value), counts


def compute_metrics(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
) -> dict[str, float | list[int]]:
    """All main-table metrics for one set of predictions."""
    ece_value, bin_counts = expected_calibration_error(probs, labels, n_bins=n_bins)
    return {
        "accuracy": accuracy(probs, labels),
        "auroc": auroc(probs, labels),
        "macro_f1": macro_f1(probs, labels),
        "nll": nll(probs, labels),
        "brier": brier_score(probs, labels),
        "ece": ece_value,
        "ece_bin_counts": bin_counts,
    }


def risk_coverage(
    probs: ArrayLike,
    labels: ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Risk-coverage curve obtained by sorting samples by confidence.

    Coverage increases from ``1/n`` to ``1``; risk is the cumulative error rate
    among the accepted samples.
    """
    probs_array, labels_array = _as_arrays(probs, labels)
    confidence = probs_array.max(axis=1)
    predictions = probs_array.argmax(axis=1)
    order = np.argsort(-confidence, kind="stable")
    correct = (predictions[order] == labels_array[order]).astype(np.float64)
    accepted = np.arange(1, correct.size + 1)
    coverage = accepted / correct.size
    risk = 1.0 - np.cumsum(correct) / accepted
    return coverage, risk


def aurc(probs: ArrayLike, labels: ArrayLike) -> float:
    """Area under the risk-coverage curve, integrated over coverage."""
    coverage, risk = risk_coverage(probs, labels)
    return float(np.sum(0.5 * (risk[1:] + risk[:-1]) * np.diff(coverage)))
