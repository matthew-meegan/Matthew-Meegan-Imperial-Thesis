import numpy as np

from abcgsv.priors import JointPrior, NormalPrior, UniformPrior


def test_roundtrip():
    prior = JointPrior([
        NormalPrior("pi", 0.0, 1.0),
        UniformPrior("phi", 0.5, 0.999),
        UniformPrior("sigma_eta", 0.02, 1.5),
    ])
    theta = np.array([[0.2, 0.9, 0.3], [-0.5, 0.7, 1.1]])
    assert np.allclose(prior.from_z(prior.to_z(theta)), theta)
    assert np.isfinite(prior.logpdf_z(prior.to_z(theta))).all()
