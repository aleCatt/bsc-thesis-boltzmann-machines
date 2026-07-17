import numpy as np
import pytest
from models.mean_field import TwoLayerRBM

def test_rbm_mask_has_expected_structure():
    bm = TwoLayerRBM(N=3, M=2)
    mask = bm._rbm_mask

    assert mask.shape == (5, 5)
    np.testing.assert_array_equal(mask, mask.T)
    np.testing.assert_array_equal(np.diag(mask), np.zeros(5))

    assert np.all(mask[np.ix_(bm.x_idx, bm.y_idx)] == 1.0)
    assert np.all(mask[np.ix_(bm.x_idx, bm.x_idx)] == 0.0)
    assert np.all(mask[np.ix_(bm.y_idx, bm.y_idx)] == 0.0)

def test_initial_weights_respect_mask_and_symmetry():
    bm = TwoLayerRBM(N=4, M=3)

    np.testing.assert_allclose(bm.J, bm.J.T)
    np.testing.assert_allclose(bm.J * (1.0 - bm._rbm_mask), np.zeros_like(bm.J))

def test_save_load_round_trip(tmp_path):
    bm = TwoLayerRBM(N=3, M=2, beta=2.0, epsilon=0.05)
    history = {"norm_dJ": [1.0, 0.5], "norm_dtheta": [0.25, 0.125]}
    path = tmp_path / "model.npz"

    bm.save(str(path), history=history)
    loaded, loaded_history = TwoLayerRBM.load(str(path))

    assert loaded.N == bm.N
    assert loaded.M == bm.M
    assert loaded.beta == bm.beta
    assert loaded.epsilon == bm.epsilon
    np.testing.assert_allclose(loaded.J, bm.J)
    np.testing.assert_allclose(loaded.theta, bm.theta)
    assert loaded_history == history

def test_predict_output_shape_and_values():
    bm = TwoLayerRBM(N=4, M=3, seed=42)
    X = np.array([[1, -1, 1, -1], [-1, 1, -1, 1]], dtype=float)
    Y_pred = bm.predict(X, gibbs_sweeps=100)

    assert Y_pred.shape == (2, 3)
    assert -1.0 <= Y_pred.min() and Y_pred.max() <= 1.0
    assert Y_pred.dtype in (np.float32, np.float64)

def test_seed_produces_identical_weights():
    bm1 = TwoLayerRBM(N=5, M=3, seed=99)
    bm2 = TwoLayerRBM(N=5, M=3, seed=99)

    np.testing.assert_allclose(bm1.J, bm2.J)

def test_different_seeds_produce_different_weights():
    bm1 = TwoLayerRBM(N=5, M=3, seed=99)
    bm2 = TwoLayerRBM(N=5, M=3, seed=100)

    assert not np.allclose(bm1.J, bm2.J)


def test_mode_a_deterministic_updates():
    bm = TwoLayerRBM(N=4, M=2, seed=7)
    W_before = bm.W.clone()

    X = np.random.choice([-1.0, 1.0], size=(4, 4))
    Y = np.random.choice([-1.0, 1.0], size=(4, 2))
    history = bm.train(X, Y, epochs=2, sweeps=5, verbose=False)

    assert len(history['norm_dJ']) == 2
    assert not np.allclose(bm.W.cpu().numpy(), W_before.cpu().numpy())
