import numpy as np
import pytest
from unittest.mock import patch

from utils.dataset import (
    build_dataset,
    build_noisy_dataset,
    build_one_hot_dataset,
    build_noisy_one_hot_dataset,
    build_mnist_gram_schmidt_dataset,
    binarize_mnist,
    pool_and_binarize,
    load_mnist_pooled_subset,
)


# build_dataset

def test_build_dataset_is_deterministic_for_seed():
    X1, Y1 = build_dataset(n_patterns=4, N=8, seed=123)
    X2, Y2 = build_dataset(n_patterns=4, N=8, seed=123)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(Y1, Y2)


def test_build_dataset_shapes_and_values():
    X, Y = build_dataset(n_patterns=4, N=8, seed=42)
    assert X.shape == (4, 8)
    assert Y.shape == (4, 2)
    assert set(np.unique(X)) == {-1.0, 1.0}
    assert set(np.unique(Y)) == {-1.0, 1.0}


def test_build_noisy_dataset_shapes_and_clean_labels():
    X_noisy, Y_noisy, X_clean, Y_clean = build_noisy_dataset(
        n_patterns=3, N=6, k=2, r=1.0, seed=7,
    )
    assert X_noisy.shape == (6, 6)
    assert Y_noisy.shape == (6, 2)
    assert X_clean.shape == (3, 6)
    assert Y_clean.shape == (3, 2)
    np.testing.assert_array_equal(X_noisy[::2], X_clean)
    np.testing.assert_array_equal(Y_noisy[::2], Y_clean)


@pytest.mark.parametrize("n_patterns,N", [(1, 5), (2, 1), (8, 8)])
def test_build_dataset_accepts_small_valid_cases(n_patterns, N):
    X, Y = build_dataset(n_patterns=n_patterns, N=N, seed=1)
    assert X.shape == (n_patterns, N)
    assert Y.shape[0] == n_patterns


def test_build_one_hot_dataset_shapes_and_values():
    X, Y = build_one_hot_dataset(n_patterns=4, N=8, seed=42)
    assert X.shape == (4, 8)
    assert Y.shape == (4, 4)
    assert set(np.unique(X)) == {-1.0, 1.0}
    assert set(np.unique(Y)) == {-1.0, 1.0}
    for i in range(4):
        for j in range(4):
            if i == j:
                assert Y[i, j] == 1.0
            else:
                assert Y[i, j] == -1.0


def test_build_noisy_one_hot_dataset_shapes_and_clean_labels():
    X_noisy, Y_noisy, X_clean, Y_clean = build_noisy_one_hot_dataset(
        n_patterns=3, N=6, k=2, r=1.0, seed=7,
    )
    assert X_noisy.shape == (6, 6)
    assert Y_noisy.shape == (6, 3)
    assert X_clean.shape == (3, 6)
    assert Y_clean.shape == (3, 3)
    np.testing.assert_array_equal(X_noisy[::2], X_clean)
    np.testing.assert_array_equal(Y_noisy[::2], Y_clean)


def test_build_mnist_gram_schmidt_dataset():
    X, Y, prototypes, Q = build_mnist_gram_schmidt_dataset(n_per_class=2, seed=42)
    assert X.shape == (20, 784)
    assert Y.shape == (20, 10)
    assert set(np.unique(X)) == {-1.0, 1.0}
    assert set(np.unique(Y)) == {-1.0, 1.0}
    assert prototypes.shape == (10, 784)
    np.testing.assert_array_almost_equal(prototypes @ prototypes.T, np.eye(10), decimal=10)
    assert Q.shape == (784, 10)
    np.testing.assert_array_almost_equal(Q.T @ Q, np.eye(10), decimal=10)


# binarize_mnist

@pytest.fixture
def synthetic_mnist():
    rng = np.random.RandomState(0)
    images = np.empty((120, 784))
    labels = np.empty(120, dtype=int)
    for c in range(10):
        images[c * 12:(c + 1) * 12] = c * 20.0
        labels[c * 12:(c + 1) * 12] = c
    perm = rng.permutation(120)
    return images[perm], labels[perm]


def test_binarize_mnist_shapes_and_values(synthetic_mnist):
    images, labels = synthetic_mnist
    X, Y = binarize_mnist(images, labels, n_per_class=5, seed=42)
    assert X.shape == (50, 784)
    assert Y.shape == (50, 10)
    assert set(np.unique(X)) <= {-1.0, 1.0}
    assert set(np.unique(Y)) == {-1.0, 1.0}


def test_binarization_threshold(synthetic_mnist):
    images, labels = synthetic_mnist
    X, Y = binarize_mnist(images, labels, n_per_class=5, seed=42)
    for row_x, row_y in zip(X, Y):
        cls = row_y.argmax()
        expected = 1.0 if cls * 20 > 127.5 else -1.0
        assert np.all(row_x == expected)


def test_binarize_mnist_balanced_one_hot(synthetic_mnist):
    images, labels = synthetic_mnist
    X, Y = binarize_mnist(images, labels, n_per_class=5, seed=42)
    assert np.all(Y.sum(axis=1) == 1.0 - 9.0)
    counts = (Y == 1.0).sum(axis=0)
    assert np.all(counts == 5)


def test_binarize_mnist_reproducible_seed(synthetic_mnist):
    images, labels = synthetic_mnist
    X1, Y1 = binarize_mnist(images, labels, n_per_class=5, seed=7)
    X2, Y2 = binarize_mnist(images, labels, n_per_class=5, seed=7)
    assert np.array_equal(X1, X2) and np.array_equal(Y1, Y2)


def test_insufficient_samples_raises(synthetic_mnist):
    images, labels = synthetic_mnist
    with pytest.raises(ValueError, match='class 0'):
        binarize_mnist(images, labels, n_per_class=13, seed=42)


# pooling

def test_pool_and_binarize():
    img = np.zeros(784)
    img[:392] = 255.0
    bin_img = pool_and_binarize(img, K=2)
    assert bin_img.shape == (14, 14)
    assert np.all(bin_img[:7, :] == 1.0)
    assert np.all(bin_img[7:, :] == -1.0)


def test_load_mnist_pooled_subset_offline():
    fake_images = np.ones((120, 784)) * 130.0
    fake_labels = np.repeat(np.arange(10), 12)
    with patch('utils.dataset.load_mnist', return_value=(fake_images, fake_labels)):
        X, Y, Q = load_mnist_pooled_subset(split='train', n_per_class=5, M_classes=10, seed=42, K=4)
        assert X.shape == (50, 49)
        assert Y.shape == (50, 10)
        assert np.all(X == 1.0)
        assert Q is None


@pytest.fixture
def varied_synthetic_mnist():
    rng = np.random.RandomState(0)
    n_per_class = 20
    images = np.empty((10 * n_per_class, 784))
    labels = np.empty(10 * n_per_class, dtype=int)
    for c in range(10):
        base = rng.uniform(50, 200, size=784)
        images[c * n_per_class:(c + 1) * n_per_class] = np.clip(
            base + rng.normal(scale=15.0, size=(n_per_class, 784)), 0, 255,
        )
        labels[c * n_per_class:(c + 1) * n_per_class] = c
    perm = rng.permutation(10 * n_per_class)
    return images[perm], labels[perm]


def test_load_mnist_pooled_subset_gs_returns_none_without_gs(varied_synthetic_mnist):
    images, labels = varied_synthetic_mnist
    with patch('utils.dataset.load_mnist', return_value=(images, labels)):
        _, _, Q = load_mnist_pooled_subset(split='train', n_per_class=10, M_classes=10, seed=1, K=4, gs=False)
        assert Q is None


def test_load_mnist_pooled_subset_gs_eval_reuses_train_Q(varied_synthetic_mnist):
    # Regression test: eval must be projected onto the SAME orthonormal basis
    # derived from training, not a basis recomputed from the eval samples.
    images, labels = varied_synthetic_mnist
    with patch('utils.dataset.load_mnist', return_value=(images, labels)):
        X_tr, _, Q_tr = load_mnist_pooled_subset(split='train', n_per_class=10, M_classes=10, seed=1, K=4, gs=True)
        assert Q_tr is not None

        # A basis independently recomputed from a different sample subset generally differs.
        _, _, Q_indep = load_mnist_pooled_subset(split='train', n_per_class=10, M_classes=10, seed=2, K=4, gs=True)
        assert not np.allclose(Q_tr, Q_indep)

        # Passing Q explicitly must reuse it exactly rather than recompute a new one.
        X_ev, _, Q_used = load_mnist_pooled_subset(split='train', n_per_class=10, M_classes=10, seed=2, K=4, gs=True, Q=Q_tr)
        np.testing.assert_array_equal(Q_used, Q_tr)
