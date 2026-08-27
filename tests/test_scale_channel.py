import numpy as np
import pytest

from abcgsv.discrepancies import METHODS, calibrated_distance, dependence_distance, prepare_observed
from abcgsv.utils import load_config


@pytest.mark.parametrize("method", METHODS)
def test_dependence_distance_is_scale_invariant_but_scale_channel_is_not(method):
    cfg = load_config()
    cfg["distance"]["ecf_n_grid"] = 7
    cfg["distance"]["wasserstein_projections"] = 12
    x = np.random.default_rng(77).normal(size=120)
    prep = prepare_observed(method, x, cfg, projection_seed=9)
    scaled = 2.5 * x
    dep = dependence_distance(prep, scaled)
    assert abs(dep) < 1e-9
    total = calibrated_distance(prep, scaled, dep_scale=1.0, marginal_scale=1.0, include_log_scale=True)
    assert total > 0.5
