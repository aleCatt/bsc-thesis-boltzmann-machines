# Code

The Python library behind the thesis experiments: four interchangeable RBM training backends, dataset builders, and evaluation helpers, with a test suite covering all of them.

## Installation

Python 3.10+ is required (the code uses modern type-hint syntax).

```bash
pip install -r requirements.txt
```

PyTorch runs on CPU by default and uses CUDA automatically when available.

## Quick start

Run from this directory (the modules are imported as `models.*` and `utils.*`):

```python
from models.parallel import TwoLayerRBM
from utils.dataset import build_one_hot_dataset
from utils.eval import evaluate

# 4 random bipolar patterns of size 16, with one-hot labels
X, Y = build_one_hot_dataset(n_patterns=4, N=16, seed=42)

model = TwoLayerRBM(N=16, M=4, beta=2.0, epsilon=0.1, seed=42)
model.train(X, Y, epochs=100, sweeps=200, verbose=False)

print(f"accuracy: {evaluate(model, X, Y):.0f}%")  # 100%
```

Every backend exposes the same interface, so swapping the import line is enough to change the training algorithm:

| Import | Negative-phase estimator |
|---|---|
| `models.parallel.TwoLayerRBM` | parallel block Gibbs sampling (PyTorch) |
| `models.async_rbm.TwoLayerRBM` | asynchronous single-spin Glauber dynamics (Numba) |
| `models.mean_field.TwoLayerRBM` | deterministic naive mean-field iterations (PyTorch) |
| `models.gaussian.GaussianTwoLayerRBM` | Gaussian hidden units, hybrid sampling (PyTorch) |

For MNIST, `utils.dataset.build_mnist_bipolar_dataset()` downloads the dataset automatically into `data/mnist/` on first use. The dataset helpers also cover binarization and block pooling:

<p align="center">
  <img src="../docs/figures/mnist_scales_bipolar.png" width="640" alt="Bipolar MNIST digits at three scales: full resolution and two levels of block pooling">
</p>

## Structure

- `models/`: the four backends. Each stores only the N×M weight block `W` and per-layer biases, and exposes the full symmetric coupling matrix `J` as a property. Common interface: `train`, `predict`, `save`/`load`, `get_weights`.
- `utils/dataset.py`: random bipolar pattern datasets (with optional noise and one-hot labels) and MNIST loading, binarization, pooling, and Gram-Schmidt projection.
- `utils/sampling.py`: the Numba Gibbs kernel and the PyTorch layer samplers shared by the backends.
- `utils/eval.py`: argmax accuracy and cosine similarity.
- `utils/experiment.py`: informed weight initialization and weight-alignment measures.
- `utils/cache.py`: a small npz/json cache with a JSON registry, used to store trained models and metrics.
- `utils/structure.py`: bipartite connectivity mask construction.

## Tests

```bash
python -m pytest tests/
```

51 tests cover each backend (masks, reproducibility, save/load round trips, training updates), cross-backend consistency with identical seeds, the dataset builders, and the cache.
