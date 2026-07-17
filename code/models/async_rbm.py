"""
Restricted Boltzmann Machine trained with asynchronous (single-spin) Glauber
dynamics, CPU-based and compiled with Numba.
"""
import numpy as np

from utils.sampling import gibbs_kernel_2l
from utils.structure import build_chain_mask

class TwoLayerRBM:
    """
    Two-layer RBM with visible layer x (N bipolar units) and hidden layer y
    (M bipolar units). Only the N×M weight block W and the per-layer biases
    theta_x, theta_y are stored; the full symmetric matrix J and the global
    bias vector theta are exposed as computed properties.
    """

    def __init__(
        self,
        N: int,
        M: int,
        beta: float = 1.0,
        epsilon: float = 0.1,
        seed: int | None = None,
    ):
        self.N = N
        self.M = M
        self.n_total = N + M
        self.beta = beta
        self.epsilon = epsilon
        self._seed = seed
        self._rng = np.random.RandomState(seed)
        self.lr = self.epsilon * self.beta / np.log(2)

        self.x_idx = np.arange(0, N)
        self.y_idx = np.arange(N, N + M)

        self.W = np.zeros((self.N, self.M))
        self.theta_x = np.zeros(self.N)
        self.theta_y = np.zeros(self.M)

        self._init_weights()

    def _init_weights(self, scale: float = 0.01) -> None:
        self.W = self._rng.standard_normal((self.N, self.M)) * scale

    @property
    def J(self) -> np.ndarray:
        J = np.zeros((self.n_total, self.n_total))
        J[np.ix_(self.x_idx, self.y_idx)] = self.W
        J[np.ix_(self.y_idx, self.x_idx)] = self.W.T
        return J

    @J.setter
    def J(self, value: np.ndarray) -> None:
        self.W = np.array(value[np.ix_(self.x_idx, self.y_idx)], dtype=float)

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([self.theta_x, self.theta_y])

    @theta.setter
    def theta(self, value: np.ndarray) -> None:
        self.theta_x = np.array(value[self.x_idx], dtype=float)
        self.theta_y = np.array(value[self.y_idx], dtype=float)

    @property
    def _rbm_mask(self) -> np.ndarray:
        return build_chain_mask([self.N, self.M])

    def _sampling(self, x_clamped: np.ndarray | None, free_indices: np.ndarray,
                  num_sweeps: int, burn_in_frac: float = 0.5):
        s = np.empty(self.n_total)
        if x_clamped is not None:
            s[:self.N] = x_clamped.astype(float)
        else:
            s[:self.N] = self._rng.choice([-1.0, 1.0], size=self.N)
        s[self.N:] = self._rng.choice([-1.0, 1.0], size=self.M)

        burn_in = int(num_sweeps * burn_in_frac)

        return gibbs_kernel_2l(
            self.W, self.theta_x, self.theta_y, s,
            free_indices.astype(np.int64),
            self.N, self.beta, num_sweeps, burn_in,
            self._rng.randint(2**31),
        )

    def train(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        epochs: int,
        sweeps: int = 1000,
        verbose: bool = True,
        verbose_interval: int = 10,
    ) -> dict:
        X = np.asarray(X_train, dtype=float)
        Y = np.asarray(Y_train, dtype=float)
        n_samples = len(X)
        all_idx = np.arange(self.n_total)
        history: dict[str, list[float]] = {'norm_dJ': [], 'norm_dtheta': []}

        for epoch in range(epochs):
            dW_plus = (X.T @ Y) / n_samples
            dtheta_x_plus = X.mean(axis=0)
            dtheta_y_plus = Y.mean(axis=0)

            dW_minus = np.zeros((self.N, self.M))
            dtheta_x_minus = np.zeros(self.N)
            dtheta_y_minus = np.zeros(self.M)
            for _ in range(n_samples):
                avg_x, avg_y, avg_xy = self._sampling(None, all_idx, sweeps)
                dW_minus += avg_xy
                dtheta_x_minus += avg_x
                dtheta_y_minus += avg_y
            dW_minus /= n_samples
            dtheta_x_minus /= n_samples
            dtheta_y_minus /= n_samples

            delta_W = self.lr * (dW_plus - dW_minus)
            delta_theta_x = self.lr * (dtheta_x_plus - dtheta_x_minus)
            delta_theta_y = self.lr * (dtheta_y_plus - dtheta_y_minus)

            self.W += delta_W
            self.theta_x += delta_theta_x
            self.theta_y += delta_theta_y

            norm_dJ = np.sqrt(2.0) * float(np.linalg.norm(delta_W))
            norm_dtheta = float(np.linalg.norm(np.concatenate([delta_theta_x, delta_theta_y])))

            history['norm_dJ'].append(norm_dJ)
            history['norm_dtheta'].append(norm_dtheta)

            if verbose and (epoch + 1) % verbose_interval == 0:
                print(f"  Epoch {epoch + 1:4d}/{epochs}  ‖ΔJ‖={norm_dJ:.4e}  ‖Δθ‖={norm_dtheta:.4e}")

        return history

    def predict(self, X: np.ndarray, gibbs_sweeps: int = 500) -> np.ndarray:
        predictions = []
        for x in np.asarray(X, dtype=float):
            _, avg_y, _ = self._sampling(x, self.y_idx, gibbs_sweeps)
            predictions.append(avg_y)
        return np.array(predictions, dtype=float)

    def save(self, path: str, history: dict | None = None) -> None:
        np.savez_compressed(
            path,
            N=self.N, M=self.M,
            beta=self.beta, epsilon=self.epsilon,
            J=self.J, theta=self.theta,
            _norm_dJ=np.array(history.get('norm_dJ', []) if history else []),
            _norm_dtheta=np.array(history.get('norm_dtheta', []) if history else []),
        )

    @classmethod
    def load(cls, path: str) -> tuple['TwoLayerRBM', dict]:
        data = np.load(path)
        model = cls(N=int(data['N']), M=int(data['M']), beta=float(data['beta']), epsilon=float(data['epsilon']))
        model.J = data['J']
        model.theta = data['theta']
        norm_dJ     = data['_norm_dJ'].tolist()  if '_norm_dJ'     in data else []
        norm_dtheta = data['_norm_dtheta'].tolist() if '_norm_dtheta' in data else []
        return model, {'norm_dJ': norm_dJ, 'norm_dtheta': norm_dtheta}

    def get_weights(self) -> dict:
        return {"J_x_y": self.W.copy(), "theta_x": self.theta_x.copy(), "theta_y": self.theta_y.copy()}

    def __repr__(self) -> str:
        return f"TwoLayerRBM(N={self.N}, M={self.M}, beta={self.beta}, epsilon={self.epsilon})"
