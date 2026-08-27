import numpy as np

from abcgsv.models import simulate_sv
from abcgsv.sv_particle_filter import bootstrap_particle_filter


def test_particle_filter_finite():
    theta = np.array([0.18, 0.9, 0.36])
    y = simulate_sv(theta, 100, np.random.default_rng(1), burn_in=100)
    out = bootstrap_particle_filter(y, theta, 100, np.random.default_rng(9))
    assert np.isfinite(out.loglik)
    assert np.isclose(out.weights.sum(), 1.0)
