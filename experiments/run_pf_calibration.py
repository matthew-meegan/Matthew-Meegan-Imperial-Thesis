#!/usr/bin/env python
"""Calibrate PMMH particle count using log-likelihood noise near the real-data posterior."""
from __future__ import annotations

import numpy as np

from abcgsv.sv_particle_filter import bootstrap_particle_filter
from abcgsv.utils import atomic_write_json, load_config, project_root, stable_seed


def _calibration_theta(cfg: dict) -> tuple[np.ndarray, str]:
    """Use the canonical L2 ABC posterior mean when available, else the frozen fallback."""
    abc_path = project_root() / "results" / "gsv_real" / "L2" / "seed_0" / "smc_result.npz"
    if abc_path.exists():
        with np.load(abc_path, allow_pickle=False) as f:
            if bool(f["complete"]):
                particles = np.asarray(f["particles"], dtype=float)
                weights = np.asarray(f["weights"], dtype=float)
                weights /= weights.sum()
                return np.sum(particles * weights[:, None], axis=0), str(abc_path)
    return np.asarray(cfg["pmmh"]["calibration_theta"], dtype=float), "config fallback"


def main() -> None:
    cfg = load_config()
    pcfg = cfg["pmmh"]
    with np.load(project_root() / "data" / "sp500_returns.npz", allow_pickle=False) as f:
        y = f["train"]
    theta, theta_source = _calibration_theta(cfg)
    R = int(pcfg["filter_calibration_replicates"])
    target = float(pcfg["target_loglik_variance"])
    rows = []
    selected = None
    for n_particles in map(int, pcfg["filter_particle_candidates"]):
        estimates = np.empty(R)
        for r in range(R):
            rng = np.random.default_rng(
                stable_seed(pcfg["base_seed"], "pf-calibration", n_particles, r)
            )
            estimates[r] = bootstrap_particle_filter(y, theta, n_particles, rng).loglik
        var = float(np.var(estimates, ddof=1))
        rows.append({
            "filter_particles": n_particles,
            "replicates": R,
            "mean_loglik": float(np.mean(estimates)),
            "variance_loglik": var,
            "sd_loglik": float(np.sqrt(var)),
        })
        print(f"particles={n_particles}: Var(log Lhat)={var:.4f}")
        if selected is None and var <= target:
            selected = n_particles
    if selected is None:
        selected = int(max(pcfg["filter_particle_candidates"]))
    out = project_root() / "results" / "pmmh"
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "pf_calibration.json", {
        "calibration_theta": theta.tolist(),
        "calibration_theta_source": theta_source,
        "target_loglik_variance": target,
        "selected_filter_particles": selected,
        "results": rows,
        "note": (
            "Selection is a pragmatic PMMH noise diagnostic near the canonical L2 "
            "ABC posterior mean, not a formal guarantee at every posterior value."
        ),
    })
    print(f"Calibration theta ({theta_source}): {theta}")
    print(f"Selected {selected} filter particles")


if __name__ == "__main__":
    main()
