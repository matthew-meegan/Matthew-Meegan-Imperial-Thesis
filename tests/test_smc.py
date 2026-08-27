from pathlib import Path

import numpy as np

from abcgsv.distance_calibration import calibrate_distance
from abcgsv.models import simulate_sv
from abcgsv.priors import prior_from_config
from abcgsv.smc_abc import run_smc_abc
from abcgsv.utils import load_config


def test_smc_completes_and_removes_partial_checkpoint(tmp_path: Path):
    cfg = load_config()
    cfg["model"]["burn_in"] = 50
    truth = np.array([cfg["model"]["truth"][k] for k in ("pi", "phi", "sigma_eta")])
    T = 80
    x = simulate_sv(truth, T, np.random.default_rng(1), burn_in=50)
    prior = prior_from_config(cfg)

    def sim(theta, rng):
        return simulate_sv(theta, T, rng, burn_in=50)

    prep, cal = calibrate_distance(x, "L1-abs", cfg, prior, sim, 24, 2, 1)
    total = np.sqrt((cal.dep_values / cal.dep_scale) ** 2 + (cal.marginal_values / cal.marginal_scale) ** 2)
    checkpoint = tmp_path / "smc_result.npz"
    result = run_smc_abc(
        prior, sim, prep, cal.dep_scale, cal.marginal_scale, total,
        n_particles=20, max_populations=1, initial_quantile=0.7,
        epsilon_quantile=0.7, minimum_acceptance_rate=1e-6,
        seed=3, n_jobs=1, batch_size=8, checkpoint_path=checkpoint,
        partial_checkpoint_every_batches=1, verbose=False,
    )
    assert result.complete
    assert checkpoint.exists()
    assert not (tmp_path / "smc_result_partial.npz").exists()
