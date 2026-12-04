import numpy as np
import pytest

from medcal.data import compute_normalization, stratified_indices


def test_split_is_disjoint_and_complete():
    labels = np.array([0] * 250 + [1] * 750)
    train_idx, calib_idx = stratified_indices(labels, 0.15, 2026)

    assert np.intersect1d(train_idx, calib_idx).size == 0
    assert np.union1d(train_idx, calib_idx).size == labels.size
    assert calib_idx.size == 150


def test_split_preserves_class_ratio():
    labels = np.array([0] * 250 + [1] * 750)
    train_idx, calib_idx = stratified_indices(labels, 0.15, 2026)
    overall = labels.mean()

    assert abs(labels[calib_idx].mean() - overall) < 0.02
    assert abs(labels[train_idx].mean() - overall) < 0.02


def test_split_is_reproducible():
    labels = np.array([0, 1] * 500)
    first = stratified_indices(labels, 0.15, 2026)
    second = stratified_indices(labels, 0.15, 2026)

    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_different_seeds_change_split():
    labels = np.array([0, 1] * 500)
    first = stratified_indices(labels, 0.15, 0)
    second = stratified_indices(labels, 0.15, 1)

    assert not np.array_equal(first[1], second[1])


def test_normalization_uses_only_given_indices():
    images = np.array([[[0, 255]], [[255, 255]]], dtype=np.uint8)
    mean, std = compute_normalization(images, np.array([0]))

    assert mean == pytest.approx(0.5)
    assert std == pytest.approx(0.5)
