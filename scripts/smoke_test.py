#!/usr/bin/env python
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from abcgsv.models import simulate_sv
from abcgsv.utils import load_config, stable_seed
from abcgsv.workflows import run_sv_fit


def main() -> None:
    cfg = load_config()
    # Keep this genuinely small: its only role is to catch import, pickling,
    # distance, checkpoint, and SMC failures before qsub.
    cfg["distance"]["ecf_n_grid"] = 7
    cfg["distance"]["wasserstein_projections"] = 12
    truth = np.asarray([cfg["model"]["truth"][k] for k in ("pi", "phi", "sigma_eta")])
    x = simulate_sv(truth, 120, np.random.default_rng(123), burn_in=200)
    with tempfile.TemporaryDirectory() as tmp:
        for method in ("L1-abs", "L2", "wass-sliced"):
            result = run_sv_fit(
                x_obs=x, method=method, config=cfg,
                output_dir=Path(tmp) / method,
                seed=stable_seed("smoke", method),
                n_particles=30, max_populations=2,
                initial_quantile=0.7, epsilon_quantile=0.7,
                minimum_acceptance_rate=0.0001,
                calibration_simulations=24,
                n_jobs=1, batch_size=16,
                truth=truth, metadata={"experiment": "smoke-test"},
                verbose=False,
            )
            assert result.complete
            assert np.isfinite(result.particles).all()
    print("SMOKE_TEST_PASSED")


if __name__ == "__main__":
    main()
