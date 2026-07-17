"""
Shared sampling kernels for Restricted Boltzmann Machine (RBM) models.
"""
import numpy as np
import torch
from numba import njit

@njit
def gibbs_kernel_2l(W: np.ndarray, theta_x: np.ndarray, theta_y: np.ndarray, s: np.ndarray, free_idx: np.ndarray, N: int, beta: float, num_sweeps: int, burn_in: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    n_free  = len(free_idx)
    M       = len(theta_y)
    sum_x   = np.zeros(N)
    sum_y   = np.zeros(M)
    sum_xy  = np.zeros((N, M))
    collect = 0

    W_T = np.ascontiguousarray(W.T)
    x = s[:N]
    y = s[N:]

    for sweep in range(num_sweeps):
        for _ in range(n_free):
            i = free_idx[np.random.randint(n_free)]
            if i < N:
                h_i = np.dot(W[i], y) + theta_x[i]
            else:
                j   = i - N
                h_i = np.dot(W_T[j], x) + theta_y[j]
            if np.random.rand() < 0.5 * (1.0 - np.tanh(beta * s[i] * h_i)):
                s[i] = -s[i]

        if sweep >= burn_in:
            sum_x  += x
            sum_y  += y
            sum_xy += np.outer(x, y)
            collect += 1

    return sum_x / collect, sum_y / collect, sum_xy / collect

def sample_layer(h: torch.Tensor, beta: float, generator: torch.Generator | None = None) -> torch.Tensor:
    p = torch.sigmoid(2.0 * beta * h)
    u = torch.rand(p.shape, device=p.device, generator=generator)
    return torch.where(u < p, 1.0, -1.0)

def random_bipolar(shape: tuple[int, ...], device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
    u = torch.rand(shape, device=device, generator=generator)
    return torch.where(u < 0.5, 1.0, -1.0)
