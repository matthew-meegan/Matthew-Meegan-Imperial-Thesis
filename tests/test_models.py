import numpy as np

from abcgsv.models import SVParameters, simulate_sv


def test_sv_simulator_shape_and_finiteness():
    theta = np.array([0.18, 0.9, 0.36])
    y, h = simulate_sv(theta, 500, np.random.default_rng(2), burn_in=100, return_latent=True)
    assert y.shape == (500,)
    assert h.shape == (500,)
    assert np.isfinite(y).all()
    assert np.isfinite(h).all()


def test_stationary_formula():
    p = SVParameters(0.2, 0.9, 0.3)
    assert np.isclose(p.stationary_mean, 2.0)
    assert np.isclose(p.stationary_variance, 0.09 / 0.19)
