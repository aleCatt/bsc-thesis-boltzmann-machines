"""
Evaluation helpers for Restricted Boltzmann Machine (RBM) experiments.
"""
import numpy as np

def evaluate(model, X: np.ndarray, Y: np.ndarray, gibbs_sweeps: int = 2000) -> float:
    Y_pred = model.predict(X, gibbs_sweeps=gibbs_sweeps)
    correct = sum(y_true.argmax() == y_hat.argmax() for y_true, y_hat in zip(Y, Y_pred))
    return correct / len(Y) * 100

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    return float(np.dot(u, v) / (norm_u * norm_v))
