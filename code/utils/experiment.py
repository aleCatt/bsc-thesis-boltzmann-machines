"""
Experiment helpers: weight extraction, alignment analysis, informed initialization.
"""
import numpy as np
from utils.eval import cosine_similarity

def weight_block(model, layers: str = 'x_y') -> np.ndarray:
    return model.get_weights()[f'J_{layers}']

def alignment_similarities(W: np.ndarray, W_target: np.ndarray) -> np.ndarray:
    if W.shape != W_target.shape:
        raise ValueError(f'shape mismatch: {W.shape} vs {W_target.shape}')
    return np.array([cosine_similarity(W[:, j], W_target[:, j]) for j in range(W.shape[1])])

def init_informed(model, W_target: np.ndarray, scale: float = 0.05, seed: int | None = None) -> None:
    rng = np.random.RandomState(seed)
    N_factor = np.sqrt(model.N)
    W_init = (W_target / N_factor) + rng.normal(scale=scale / N_factor, size=W_target.shape)
    J = model.J
    J[np.ix_(model.x_idx, model.y_idx)] = W_init
    J[np.ix_(model.y_idx, model.x_idx)] = W_init.T
    model.J = J
