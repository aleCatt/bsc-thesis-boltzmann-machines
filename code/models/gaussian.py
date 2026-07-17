"""
Restricted Boltzmann Machine with bipolar visible units and continuous
Gaussian hidden units. Batched over samples with PyTorch (GPU if available).
"""
import math
import torch
import numpy as np

from utils.sampling import sample_layer, random_bipolar
from utils.structure import build_chain_mask

class GaussianTwoLayerRBM:
    def __init__(self, N: int, M: int, beta: float = 1.0, epsilon: float = 0.1, seed: int | None = None):
        self.N = N
        self.M = M
        self.n_total = N + M
        self.beta = beta
        self.epsilon = epsilon
        self._seed = seed
        self.lr = self.epsilon * self.beta / np.log(2)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gen = torch.Generator(device=self.device)
        if seed is not None:
            self.gen.manual_seed(seed)

        self.x_idx = np.arange(0, N)
        self.y_idx = np.arange(N, N + M)

        self.W = torch.zeros((self.N, self.M), dtype=torch.float32, device=self.device)
        self.theta_x = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.theta_y = torch.zeros(self.M, dtype=torch.float32, device=self.device)
        self._init_weights()

    def _init_weights(self, scale: float = 0.01) -> None:
        rng = np.random.RandomState(self._seed)
        W_xy = rng.standard_normal((self.N, self.M)) * scale
        self.W = torch.tensor(W_xy, dtype=torch.float32, device=self.device)

    @property
    def J(self) -> np.ndarray:
        J = np.zeros((self.n_total, self.n_total))
        W_np = self.W.detach().cpu().numpy()
        J[np.ix_(self.x_idx, self.y_idx)] = W_np
        J[np.ix_(self.y_idx, self.x_idx)] = W_np.T
        return J

    @J.setter
    def J(self, value: np.ndarray) -> None:
        W_val = value[np.ix_(self.x_idx, self.y_idx)]
        self.W = torch.tensor(W_val, dtype=torch.float32, device=self.device)

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([self.theta_x.detach().cpu().numpy(), self.theta_y.detach().cpu().numpy()])

    @theta.setter
    def theta(self, value: np.ndarray) -> None:
        self.theta_x = torch.tensor(value[self.x_idx], dtype=torch.float32, device=self.device)
        self.theta_y = torch.tensor(value[self.y_idx], dtype=torch.float32, device=self.device)

    @property
    def _rbm_mask(self) -> np.ndarray:
        return build_chain_mask([self.N, self.M])

    def train(self, X_train: np.ndarray, Y_train: np.ndarray, epochs: int, sweeps: int = 1000, verbose: bool = True, verbose_interval: int = 10) -> dict:
        X = torch.tensor(X_train, dtype=torch.float32, device=self.device)
        Y = torch.tensor(Y_train, dtype=torch.float32, device=self.device)
        n_samples = X.shape[0]
        history = {'norm_dJ': [], 'norm_dtheta': []}

        for epoch in range(epochs):
            dW_plus = (X.T @ Y) / n_samples
            dtheta_x_plus = X.mean(dim=0)
            dtheta_y_plus = Y.mean(dim=0)

            x_state = random_bipolar((n_samples, self.N), self.device, self.gen)
            y_state = torch.randn((n_samples, self.M), device=self.device, generator=self.gen) / math.sqrt(self.beta)

            for _ in range(sweeps):
                h_y = x_state @ self.W + self.theta_y
                noise = torch.randn(h_y.shape, device=self.device, generator=self.gen, dtype=h_y.dtype)
                y_state = h_y + noise / math.sqrt(self.beta)
                h_x = y_state @ self.W.T + self.theta_x
                x_state = sample_layer(h_x, self.beta, self.gen)

            dW_minus = (x_state.T @ y_state) / n_samples
            dtheta_x_minus = x_state.mean(dim=0)
            dtheta_y_minus = y_state.mean(dim=0)

            delta_W = self.lr * (dW_plus - dW_minus)
            delta_theta_x = self.lr * (dtheta_x_plus - dtheta_x_minus)
            delta_theta_y = self.lr * (dtheta_y_plus - dtheta_y_minus)

            self.W += delta_W
            self.theta_x += delta_theta_x
            self.theta_y += delta_theta_y

            norm_dW = float(torch.linalg.norm(delta_W).cpu().numpy())
            norm_dJ = np.sqrt(2.0) * norm_dW
            norm_dtheta = float(torch.linalg.norm(torch.cat([delta_theta_x, delta_theta_y])).cpu().numpy())

            history['norm_dJ'].append(norm_dJ)
            history['norm_dtheta'].append(norm_dtheta)

        return history

    def predict(self, X: np.ndarray, gibbs_sweeps: int = 500) -> np.ndarray:
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        return (X_t @ self.W + self.theta_y).cpu().numpy()

    def save(self, path: str, history: dict | None = None) -> None:
        np.savez_compressed(
            path, N=self.N, M=self.M, beta=self.beta, epsilon=self.epsilon, J=self.J, theta=self.theta,
            _norm_dJ=np.array(history.get('norm_dJ', []) if history else []),
            _norm_dtheta=np.array(history.get('norm_dtheta', []) if history else []),
        )

    @classmethod
    def load(cls, path: str) -> tuple['GaussianTwoLayerRBM', dict]:
        data = np.load(path)
        model = cls(N=int(data['N']), M=int(data['M']), beta=float(data['beta']), epsilon=float(data['epsilon']))
        model.J = data['J']
        model.theta = data['theta']
        return model, {'norm_dJ': data['_norm_dJ'].tolist(), 'norm_dtheta': data['_norm_dtheta'].tolist()}

    def get_weights(self) -> dict:
        return {
            "J_x_y": self.W.detach().cpu().numpy().copy(),
            "theta_x": self.theta_x.detach().cpu().numpy().copy(),
            "theta_y": self.theta_y.detach().cpu().numpy().copy()
        }
