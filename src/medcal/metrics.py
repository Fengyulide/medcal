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
    """计算 Top-1 准确率。"""
    probs_array, labels_array = _as_arrays(probs, labels)
    predictions = probs_array.argmax(axis=1)
    return float((predictions == labels_array).mean())


def macro_f1(probs: ArrayLike, labels: ArrayLike) -> float:
    """计算宏平均 F1 分数。"""
    probs_array, labels_array = _as_arrays(probs, labels)
    predictions = probs_array.argmax(axis=1)
    return float(f1_score(labels_array, predictions, average="macro"))


def nll(probs: ArrayLike, labels: ArrayLike, eps: float = 1e-12) -> float:
    """计算真实类别的负对数似然。"""
    probs_array, labels_array = _as_arrays(probs, labels)
    true_probs = probs_array[np.arange(labels_array.size), labels_array]
    return float(-np.log(np.clip(true_probs, eps, 1.0)).mean())


def brier_score(probs: ArrayLike, labels: ArrayLike) -> float:
    """计算多分类 Brier 分数。"""
    probs_array, labels_array = _as_arrays(probs, labels)
    onehot = np.zeros_like(probs_array)
    onehot[np.arange(labels_array.size), labels_array] = 1.0
    return float(np.mean(np.sum((probs_array - onehot) ** 2, axis=1)))


def auroc(probs: ArrayLike, labels: ArrayLike) -> float:
    """计算 AUROC，多分类采用一对其余的宏平均。"""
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
    """计算等宽分箱 ECE，并返回每个箱的样本数。

    分箱采用左开右闭区间 ``(bins[i], bins[i + 1]]``。二分类的最大概率至少为 0.5，
    低置信度区间大多为空，因此报告 ECE 时同时列出 ``bin_counts``。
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
    """计算一组预测对应的主结果表指标。"""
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
    """按置信度从高到低排序，计算风险–覆盖率曲线。

    覆盖率从 ``1/n`` 增至 ``1``，风险为已接受样本的累计错误率。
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
    """沿覆盖率积分，计算风险–覆盖率曲线下面积。"""
    coverage, risk = risk_coverage(probs, labels)
    return float(np.sum(0.5 * (risk[1:] + risk[:-1]) * np.diff(coverage)))
