import numpy as np

from abcgsv.utils import weighted_quantile


def test_weighted_quantile_equal_weights_matches_roughly():
    x = np.arange(10.0)
    q = weighted_quantile(x, 0.5, np.ones(10))
    assert np.isclose(q, 4.5)
