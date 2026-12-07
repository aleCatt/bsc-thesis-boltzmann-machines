# Training Algorithms for Boltzmann Machines

Bachelor's thesis in Mathematical Sciences for Artificial Intelligence, Sapienza University of Rome (July 2026).

The thesis studies four training algorithms for two-layer Restricted Boltzmann Machines (RBMs) on bipolar (±1) data. All four minimize the same Kullback-Leibler objective and differ only in how they estimate the negative phase of the gradient: asynchronous Glauber dynamics, parallel block Gibbs sampling, deterministic naive mean-field iterations, and a variant with continuous Gaussian hidden units. They are compared on synthetic random patterns and on a binarized MNIST task, looking at storage capacity, convergence, and the effect of informed weight initialization.

<p align="center">
  <img src="docs/figures/model_structure.png" width="480" alt="Two-layer RBM: visible units x connected to hidden units y through the weight matrix W">
</p>

## What is in this repository

| Folder | Contents |
|---|---|
| [`code/`](code/) | The Python library used for the thesis experiments: the four RBM backends, dataset and evaluation utilities, and the test suite. |
| [`thesis/`](thesis/) | The full thesis PDF. |
| [`presentation/`](presentation/) | The defence slides PDF and a beamer template extracted from them. |

## Quick start

See [`code/README.md`](code/README.md) for installation and a runnable example.

```bash
cd code
pip install -r requirements.txt
python -m pytest tests/   # optional check, MNIST downloads automatically
```

## The four training algorithms

<p align="center">
  <img src="docs/figures/algorithmic_flow.png" width="640" alt="Schematic of the four negative-phase estimators: asynchronous Glauber, parallel block Gibbs, mean-field, Gaussian relaxation">
</p>

The positive phase is identical for all four (clamped data statistics). The backends differ only in the Markov chain, or fixed-point iteration, used to estimate the model statistics.

## Sample result

<p align="center">
  <img src="docs/figures/trajectories_comparison.png" width="800" alt="Accuracy and weight alignment over training for the four algorithms on Rademacher patterns, MNIST, and Gram-Schmidt projected MNIST">
</p>

Accuracy and weight alignment over 200 epochs for the four algorithms, with standard (solid) and informed (dashed) initialization, on random Rademacher patterns, MNIST, and Gram-Schmidt projected MNIST. Chapter 4 of the thesis discusses these curves in detail.

## Key results (final epoch, N = 196, M = 10, β = 2.0, 200 epochs, ε = 5·10⁻⁴)

Accuracy on MNIST with standard random vs. Hopfield-dual-informed initialisation (thesis, Table 4.2):

| Algorithm | Standard init | Informed init |
|---|---|---|
| Asynchronous Glauber | 10.0% | 10.0% |
| Parallel block Gibbs | 10.0% | 10.0% |
| Mean-field | 11.0% | **58.0%** |
| Gaussian relaxation | 70.0% | 72.0% |

On synthetic Rademacher patterns all four reach 100%. The empirical retrieval/spin-glass crossover is two to three times above the Hebbian bound α_c ≈ 0.138, while on MNIST retrieval collapses at loading ratios of a few hundredths.

## Limitations

One implementation of each algorithm, one architecture, one training schedule and one negative-phase sweep budget; most phase-diagram cells are a single run, so there are no error bars. The thesis states these limits in Chapter 5.

## Citation

> A. Cattaneo, *Training Algorithms for Boltzmann Machines*, Bachelor's thesis, Sapienza University of Rome, 2026 (advisor: E. Agliari).

## License

- Code and presentation template: [MIT](LICENSE).
- Thesis and presentation PDFs: [CC BY 4.0](LICENSE-docs).
