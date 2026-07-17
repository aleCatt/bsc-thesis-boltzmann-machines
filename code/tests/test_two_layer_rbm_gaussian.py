import numpy as np
import pytest
import torch
from models.gaussian import GaussianTwoLayerRBM
from utils.experiment import init_informed

def test_rbm_mask_has_expected_structure():
    bm = GaussianTwoLayerRBM(N=3, M=2)
    mask = bm._rbm_mask

    assert mask.shape == (5, 5)
    np.testing.assert_array_equal(mask, mask.T)
    np.testing.assert_array_equal(np.diag(mask), np.zeros(5))

    assert np.all(mask[np.ix_(bm.x_idx, bm.y_idx)] == 1.0)
    assert np.all(mask[np.ix_(bm.x_idx, bm.x_idx)] == 0.0)
    assert np.all(mask[np.ix_(bm.y_idx, bm.y_idx)] == 0.0)

def test_initial_weights_respect_mask_and_symmetry():
    bm = GaussianTwoLayerRBM(N=4, M=3)

    np.testing.assert_allclose(bm.J, bm.J.T)
    np.testing.assert_allclose(bm.J * (1.0 - bm._rbm_mask), np.zeros_like(bm.J))

def test_save_load_round_trip(tmp_path):
    bm = GaussianTwoLayerRBM(N=3, M=2, beta=2.0, epsilon=0.05)
    history = {"norm_dJ": [1.0, 0.5], "norm_dtheta": [0.25, 0.125]}
    path = tmp_path / "model.npz"

    bm.save(str(path), history=history)
    loaded, loaded_history = GaussianTwoLayerRBM.load(str(path))

    assert loaded.N == bm.N
    assert loaded.M == bm.M
    assert loaded.beta == bm.beta
    assert loaded.epsilon == bm.epsilon
    np.testing.assert_allclose(loaded.J, bm.J)
    np.testing.assert_allclose(loaded.theta, bm.theta)
    assert loaded_history == history

def test_predict_output_shape_and_values():
    bm = GaussianTwoLayerRBM(N=4, M=3, seed=42)
    X = np.array([[1, -1, 1, -1], [-1, 1, -1, 1]], dtype=float)
    Y_pred = bm.predict(X, gibbs_sweeps=100)

    assert Y_pred.shape == (2, 3)
    assert Y_pred.dtype == np.float32 or Y_pred.dtype == np.float64
    assert not set(np.unique(Y_pred)).issubset({-1.0, 1.0})

def test_seed_produces_identical_weights():
    bm1 = GaussianTwoLayerRBM(N=5, M=3, seed=99)
    bm2 = GaussianTwoLayerRBM(N=5, M=3, seed=99)

    np.testing.assert_allclose(bm1.J, bm2.J)

def test_different_seeds_produce_different_weights():
    bm1 = GaussianTwoLayerRBM(N=5, M=3, seed=99)
    bm2 = GaussianTwoLayerRBM(N=5, M=3, seed=100)

    assert not np.allclose(bm1.J, bm2.J)

def test_mode_a_train_updates_weights():
    bm = GaussianTwoLayerRBM(N=4, M=2, seed=7)
    W_before = bm.W.clone()

    X = np.random.choice([-1.0, 1.0], size=(4, 4))
    Y = np.random.normal(size=(4, 2))
    bm.train(X, Y, epochs=2, sweeps=5, verbose=False)

    assert not np.allclose(bm.W.cpu().numpy(), W_before.cpu().numpy())

def test_qr_informed_init():
    bm = GaussianTwoLayerRBM(N=6, M=3, seed=42)
    
    W_orth, _ = np.linalg.qr(np.random.randn(6, 3))
    W_target = W_orth * np.sqrt(bm.N)
    
    init_informed(bm, W_target, scale=0.0, seed=42)
    
    W_init = bm.W.cpu().numpy()
    
    gram_matrix = W_init.T @ W_init
    np.testing.assert_allclose(gram_matrix, np.eye(3), atol=1e-5)
