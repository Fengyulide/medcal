import numpy as np
import pytest

from medcal.metrics import (
    accuracy,
    aurc,
    auroc,
    brier_score,
    compute_metrics,
    expected_calibration_error,
    macro_f1,
    nll,
    risk_coverage,
)


def test_accuracy_returns_one_for_identical_predictions():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    assert accuracy(probs, labels) == pytest.approx(1.0)


def test_macro_f1_returns_one_for_identical_predictions():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    assert macro_f1(probs, labels) == pytest.approx(1.0)


def test_nll_matches_hand_computed_value():
    probs = np.array([[0.8, 0.2], [0.3, 0.7]])
    labels = np.array([0, 1])
    expected = -(np.log(0.8) + np.log(0.7)) / 2
    assert nll(probs, labels) == pytest.approx(expected)


def test_brier_score_matches_hand_computed_value():
    probs = np.array([[0.8, 0.2]])
    labels = np.array([0])
    assert brier_score(probs, labels) == pytest.approx(0.08)


def test_auroc_returns_one_for_perfect_separation():
    probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9]])
    labels = np.array([0, 0, 1])
    assert auroc(probs, labels) == pytest.approx(1.0)


def test_ece_is_zero_for_perfect_predictions():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1])
    value, counts = expected_calibration_error(probs, labels, n_bins=15)
    assert value == pytest.approx(0.0)
    assert sum(counts) == 2


def test_ece_matches_hand_computed_value_for_overconfident_errors():
    probs = np.tile(np.array([0.9, 0.1]), (10, 1))
    labels = np.ones(10, dtype=np.int64)
    value, counts = expected_calibration_error(probs, labels, n_bins=15)
    assert value == pytest.approx(0.9)
    assert sum(counts) == 10
    assert max(counts) == 10


def test_risk_coverage_ends_at_full_coverage():
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2]])
    labels = np.array([0, 1, 0])
    coverage, risk = risk_coverage(probs, labels)
    assert coverage[0] == pytest.approx(1 / 3)
    assert coverage[-1] == pytest.approx(1.0)
    assert np.allclose(risk, 0.0)


def test_risk_coverage_starts_with_the_most_confident_error():
    probs = np.array([[0.95, 0.05], [0.55, 0.45]])
    labels = np.array([1, 0])
    coverage, risk = risk_coverage(probs, labels)
    assert risk[0] == pytest.approx(1.0)
    assert risk[-1] == pytest.approx(0.5)
    assert coverage[-1] == pytest.approx(1.0)


def test_aurc_is_zero_for_perfect_ranking():
    probs = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2]])
    labels = np.array([0, 1, 0])
    assert aurc(probs, labels) == pytest.approx(0.0)


def test_aurc_matches_hand_computed_trapezoid():
    probs = np.array([[0.95, 0.05], [0.55, 0.45]])
    labels = np.array([1, 0])
    assert aurc(probs, labels) == pytest.approx(0.375)


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="same number of samples"):
        accuracy(np.array([[0.8, 0.2]]), np.array([0, 1]))


def test_compute_metrics_returns_all_main_table_entries():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1])
    metrics = compute_metrics(probs, labels, n_bins=15)

    assert set(metrics) == {
        "accuracy",
        "auroc",
        "macro_f1",
        "nll",
        "brier",
        "ece",
        "ece_bin_counts",
    }
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["ece"] == pytest.approx(0.0)
    assert len(metrics["ece_bin_counts"]) == 15
