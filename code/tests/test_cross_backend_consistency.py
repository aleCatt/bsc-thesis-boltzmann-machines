"""
Cross-backend consistency: the asynchronous, parallel and mean_field
families implement the same model, so with identical seeds they must agree
on initialization, and on an easy task they must all learn it and converge
to similar weights (samplers differ by design, so only loose statistical
agreement is expected for trained weights).
"""
import numpy as np

from models.async_rbm import TwoLayerRBM as AsyncRBM
from models.parallel import TwoLayerRBM as ParallelRBM
from models.mean_field import TwoLayerRBM as MeanFieldRBM

from utils.eval import evaluate, cosine_similarity

BACKENDS = {
    'asynchronous': AsyncRBM,
    'parallel': ParallelRBM,
    'mean_field': MeanFieldRBM,
}


def test_identical_seeded_initialization():
    models = {name: cls(N=8, M=3, seed=123) for name, cls in BACKENDS.items()}
    J_ref = models['asynchronous'].J
    for name, model in models.items():
        np.testing.assert_allclose(model.J, J_ref, atol=1e-6,
                                   err_msg=f"{name} initial J differs")


def test_backends_agree_on_trivial_task():
    N, M = 16, 1
    X = np.vstack([np.ones(N), -np.ones(N)])
    Y = np.array([[1.0], [-1.0]])

    trained_W = {}
    for name, cls in BACKENDS.items():
        model = cls(N=N, M=M, beta=2.0, epsilon=0.1, seed=42)
        model.train(X, Y, epochs=20, sweeps=200, verbose=False)
        acc = evaluate(model, X, Y, gibbs_sweeps=500)
        assert acc == 100.0, f"{name} failed the trivial task (accuracy {acc}%)"
        trained_W[name] = model.J[np.ix_(model.x_idx, model.y_idx)].ravel()

    names = list(trained_W)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sim = cosine_similarity(trained_W[names[i]], trained_W[names[j]])
            assert sim > 0.8, (
                f"trained weights of {names[i]} and {names[j]} "
                f"poorly aligned (cosine {sim:.3f})"
            )
