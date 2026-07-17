"""
Connectivity-structure helpers shared by all RBM model families.
"""
import numpy as np

def build_chain_mask(layer_sizes: list[int]) -> np.ndarray:
    n_total = int(sum(layer_sizes))
    offsets = np.concatenate([[0], np.cumsum(layer_sizes)]).astype(int)
    mask = np.zeros((n_total, n_total))
    for a in range(len(layer_sizes) - 1):
        i = np.arange(offsets[a],     offsets[a + 1])
        j = np.arange(offsets[a + 1], offsets[a + 2])
        mask[np.ix_(i, j)] = 1.0
        mask[np.ix_(j, i)] = 1.0
    np.fill_diagonal(mask, 0.0)
    return mask
