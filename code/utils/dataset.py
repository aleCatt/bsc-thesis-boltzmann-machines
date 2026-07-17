"""
Dataset generation helpers for Restricted Boltzmann Machine (RBM) experiments.
"""
import gzip
import math
import os
import urllib.request
import numpy as np

_MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_MNIST_FILES = {
    'train': ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz'),
    'test': ('t10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz'),
}
_DEFAULT_MNIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'mnist',
)

def _check_pattern_capacity(n_patterns: int, N: int) -> None:
    if n_patterns > 2 ** N:
        raise ValueError(f"cannot draw {n_patterns} distinct ±1 patterns of size N={N} (only {2 ** N} exist)")

def build_dataset(n_patterns: int, N: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    _check_pattern_capacity(n_patterns, N)
    rng = np.random.RandomState(seed)
    seen: set = set()
    rows: list = []
    while len(rows) < n_patterns:
        row = tuple(rng.choice([-1, 1], size=N))
        if row not in seen:
            seen.add(row)
            rows.append(list(row))
    X = np.array(rows, dtype=float)

    M = max(1, math.ceil(math.log2(n_patterns)))
    Y = np.zeros((n_patterns, M), dtype=float)
    for i in range(n_patterns):
        bits = [(i >> b) & 1 for b in range(M)]
        Y[i] = np.array([-1.0 if b == 0 else 1.0 for b in bits])
    return X, Y

def build_noisy_dataset(n_patterns: int, N: int, k: int, r: float, seed: int = 42, noise_seed: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if noise_seed is None:
        noise_seed = seed
    noise_rng = np.random.RandomState(noise_seed)
    X_clean, Y_clean = build_dataset(n_patterns, N, seed=seed)
    X_noisy = np.empty((n_patterns * k, N), dtype=float)
    Y_noisy = np.empty((n_patterns * k, Y_clean.shape[1]), dtype=float)
    p = (1.0 + r) / 2.0

    for i in range(n_patterns):
        xi  = X_clean[i]
        yi  = Y_clean[i]
        for a in range(k):
            chi = noise_rng.choice([-1.0, 1.0], size=N, p=[1 - p, p])
            X_noisy[i * k + a] = xi * chi
            Y_noisy[i * k + a] = yi
    return X_noisy, Y_noisy, X_clean, Y_clean

def _download_mnist(data_dir: str = _DEFAULT_MNIST_DIR) -> None:
    os.makedirs(data_dir, exist_ok=True)
    for fname in (f for pair in _MNIST_FILES.values() for f in pair):
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            urllib.request.urlretrieve(_MNIST_MIRROR + fname, path)

def load_mnist(split: str = 'train', data_dir: str = _DEFAULT_MNIST_DIR) -> tuple[np.ndarray, np.ndarray]:
    if split not in _MNIST_FILES:
        raise ValueError(f"split must be 'train' or 'test', got '{split}'")
    _download_mnist(data_dir)
    img_file, lbl_file = _MNIST_FILES[split]
    with gzip.open(os.path.join(data_dir, img_file), 'rb') as f:
        images = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    with gzip.open(os.path.join(data_dir, lbl_file), 'rb') as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return images.reshape(-1, 784).astype(float), labels.astype(int)

def build_mnist_bipolar_dataset(n_per_class: int = 50, seed: int = 42, split: str = 'train', data_dir: str = _DEFAULT_MNIST_DIR) -> tuple[np.ndarray, np.ndarray]:
    images, labels = load_mnist(split=split, data_dir=data_dir)
    return binarize_mnist(images, labels, n_per_class=n_per_class, seed=seed)

def _sample_balanced_indices(labels: np.ndarray, n_per_class: int = 50, seed: int = 42) -> list[int]:
    rng = np.random.RandomState(seed)
    chosen: list[int] = []
    for cls in range(10):
        cls_idx = np.flatnonzero(labels == cls)
        if len(cls_idx) < n_per_class:
            raise ValueError(f"class {cls} has only {len(cls_idx)} samples, need {n_per_class}")
        chosen.extend(rng.choice(cls_idx, size=n_per_class, replace=False).tolist())
    return chosen

def binarize_mnist(images: np.ndarray, labels: np.ndarray, n_per_class: int = 50, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    chosen = _sample_balanced_indices(labels, n_per_class=n_per_class, seed=seed)
    X_rows, Y_rows = [], []
    for i in chosen:
        cls = labels[i]
        X_rows.append(np.where(images[i] > 127.5, 1.0, -1.0))
        y = -np.ones(10)
        y[cls] = 1.0
        Y_rows.append(y)
    return np.array(X_rows, dtype=float), np.array(Y_rows, dtype=float)

def build_one_hot_dataset(n_patterns: int, N: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    _check_pattern_capacity(n_patterns, N)
    rng = np.random.RandomState(seed)
    seen = set()
    rows = []
    while len(rows) < n_patterns:
        row = tuple(rng.choice([-1, 1], size=N))
        if row not in seen:
            seen.add(row)
            rows.append(list(row))
    X = np.array(rows, dtype=float)
    Y = -np.ones((n_patterns, n_patterns), dtype=float)
    np.fill_diagonal(Y, 1.0)
    return X, Y

def build_noisy_one_hot_dataset(n_patterns: int, N: int, k: int, r: float, seed: int = 42, noise_seed: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if noise_seed is None:
        noise_seed = seed
    noise_rng = np.random.RandomState(noise_seed)
    X_clean, Y_clean = build_one_hot_dataset(n_patterns, N, seed=seed)
    X_noisy = np.empty((n_patterns * k, N), dtype=float)
    Y_noisy = np.empty((n_patterns * k, n_patterns), dtype=float)
    p = (1.0 + r) / 2.0

    for i in range(n_patterns):
        xi  = X_clean[i]
        yi  = Y_clean[i]
        for a in range(k):
            chi = noise_rng.choice([-1.0, 1.0], size=N, p=[1 - p, p])
            X_noisy[i * k + a] = xi * chi
            Y_noisy[i * k + a] = yi
    return X_noisy, Y_noisy, X_clean, Y_clean

def compute_mnist_average_patterns(n_per_class: int = 50, seed: int = 42) -> np.ndarray:
    images, labels = load_mnist(split='train')
    chosen = _sample_balanced_indices(labels, n_per_class=n_per_class, seed=seed)
    images_chosen = images[chosen]
    labels_chosen = labels[chosen]
    avg = np.zeros((10, 784))
    for cls in range(10):
        avg[cls] = images_chosen[labels_chosen == cls].mean(axis=0)
    return avg / 127.5 - 1.0

def build_mnist_gram_schmidt_dataset(n_per_class: int = 50, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    images, labels = load_mnist(split='train')
    chosen = _sample_balanced_indices(labels, n_per_class=n_per_class, seed=seed)
    images_chosen = images[chosen]
    labels_chosen = labels[chosen]

    avg = np.zeros((10, 784))
    for cls in range(10):
        avg[cls] = images_chosen[labels_chosen == cls].mean(axis=0)
    avg = avg / 127.5 - 1.0

    X_rows, Y_rows = [], []
    for i in chosen:
        cls = labels[i]
        X_rows.append(np.where(images[i] > 127.5, 1.0, -1.0))
        y = -np.ones(10)
        y[cls] = 1.0
        Y_rows.append(y)
    X = np.array(X_rows, dtype=float)
    Y = np.array(Y_rows, dtype=float)

    Q, _ = np.linalg.qr(avg.T)
    orthogonal_prototypes = Q.T
    X_gs = np.sign(X @ Q @ Q.T)
    X_gs[X_gs == 0.0] = 1.0
    return X_gs, Y, orthogonal_prototypes, Q

def pool_and_binarize(img: np.ndarray, K: int) -> np.ndarray:
    new_dim = 28 // K
    img_reshaped = img.reshape(28, 28)
    img_blocks = img_reshaped.reshape(new_dim, K, new_dim, K)
    img_pooled = img_blocks.mean(axis=(1, 3))
    return np.where(img_pooled > 127.5, 1.0, -1.0)

def load_mnist_pooled_subset(split: str = 'train', n_per_class: int = 50, M_classes: int = 10, seed: int = 42, K: int = 4, gs: bool = False, data_dir: str = _DEFAULT_MNIST_DIR, Q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Q: precomputed Gram-Schmidt basis to project onto (e.g. from a prior
    call on the training split). If gs=True and Q is None, a new basis is
    computed from this split's own class averages and returned; callers
    must reuse the training-derived Q for the eval split, otherwise train
    and eval would be expressed in different orthonormal subspaces.
    """
    images, labels = load_mnist(split=split, data_dir=data_dir)
    rng = np.random.RandomState(seed)
    chosen = []
    for cls in range(M_classes):
        cls_idx = np.flatnonzero(labels == cls)
        if len(cls_idx) < n_per_class:
            raise ValueError(f"class {cls} has only {len(cls_idx)} samples, need {n_per_class}")
        chosen.extend(rng.choice(cls_idx, size=n_per_class, replace=False).tolist())
    images_chosen = images[chosen]
    labels_chosen = labels[chosen]

    num_samples = len(images_chosen)
    new_dim = 28 // K
    images_reshaped = images_chosen.reshape(num_samples, 28, 28)
    images_blocks = images_reshaped.reshape(num_samples, new_dim, K, new_dim, K)
    images_pooled = images_blocks.mean(axis=(2, 4)).reshape(num_samples, -1)

    X = np.where(images_pooled > 127.5, 1.0, -1.0)
    Y = -np.ones((num_samples, M_classes))
    for idx, cls in enumerate(labels_chosen):
        Y[idx, cls] = 1.0

    if gs:
        if Q is None:
            avg = np.zeros((M_classes, new_dim * new_dim))
            for cls in range(M_classes):
                cls_subset_idx = np.flatnonzero(labels_chosen == cls)
                avg[cls] = images_pooled[cls_subset_idx].mean(axis=0)
            avg = avg / 127.5 - 1.0
            Q, _ = np.linalg.qr(avg.T)
        X_gs = np.sign(X @ Q @ Q.T)
        X_gs[X_gs == 0.0] = 1.0
        X = X_gs
    return X, Y, (Q if gs else None)
