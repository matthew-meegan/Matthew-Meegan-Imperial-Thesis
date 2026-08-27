import numpy as np
import pytest

from abcgsv.discrepancies import METHODS, dependence_distance, prepare_observed
from abcgsv.utils import load_config


@pytest.mark.parametrize("method", METHODS)
def test_zero_self_distance(method):
    cfg = load_config()
    cfg["distance"]["ecf_n_grid"] = 7
    cfg["distance"]["wasserstein_projections"] = 12
    x = np.random.default_rng(3).normal(size=120)
    prep = prepare_observed(method, x, cfg, projection_seed=4)
    value = dependence_distance(prep, x.copy())
    assert np.isfinite(value)
    assert abs(value) < 1e-10
