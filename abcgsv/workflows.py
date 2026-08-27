from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .distance_calibration import calibrate_distance
from .discrepancies import METHODS
from .models import PARAMETER_NAMES, simulate_sv
from .priors import prior_from_config
from .results import save_run_metadata
from .smc_abc import SMCResult, load_smc_result, run_smc_abc
from .utils import atomic_write_json, ensure_dir, sha256_array, stable_seed


def run_sv_fit(
    x_obs: np.ndarray,
    method: str,
    config: dict[str, Any],
    output_dir: str | Path,
    seed: int,
    n_particles: int,
    max_populations: int,
    initial_quantile: float,
    epsilon_quantile: float,
    minimum_acceptance_rate: float,
    calibration_simulations: int,
    n_jobs: int,
    batch_size: int,
    truth: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    verbose: bool = True,
) -> SMCResult:
    if method not in METHODS:
        raise ValueError(method)
    output_dir = ensure_dir(output_dir)
    checkpoint = output_dir / "smc_result.npz"
    metadata_path = output_dir / "metadata.json"
    spec_path = output_dir / "run_spec.json"
    T = len(x_obs)
    burn_in = int(config["model"]["burn_in"])
    run_spec = {
        "schema_version": 1,
        "method": method,
        "T": int(T),
        "observed_sha256": sha256_array(np.asarray(x_obs, dtype=float)),
        "seed": int(seed),
        "truth": None if truth is None else np.asarray(truth, dtype=float).tolist(),
        "prior": config["prior"],
        "distance_config": config["distance"],
        "model_config": config["model"],
        "smc_config": {
            "particles": int(n_particles),
            "max_populations": int(max_populations),
            "initial_quantile": float(initial_quantile),
            "epsilon_quantile": float(epsilon_quantile),
            "minimum_acceptance_rate": float(minimum_acceptance_rate),
            "calibration_simulations": int(calibration_simulations),
            "batch_size": int(batch_size),
        },
        "metadata": metadata or {},
    }
    if spec_path.exists():
        existing_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if existing_spec != run_spec:
            raise RuntimeError(
                f"Run specification mismatch in {output_dir}. "
                "Use a new output directory or remove the old checkpoint deliberately."
            )
    else:
        atomic_write_json(spec_path, run_spec)
    # Completed jobs return immediately on resubmission. This avoids repeating
    # prior-predictive calibration merely to discover that a fit is done.
    if checkpoint.exists():
        existing = load_smc_result(checkpoint)
        if existing.complete and metadata_path.exists():
            return existing
    prior = prior_from_config(config)

    def simulate(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return simulate_sv(theta, T=T, rng=rng, burn_in=burn_in)

    prep, calibration = calibrate_distance(
        x_obs=x_obs,
        method=method,
        config=config,
        prior=prior,
        simulate=simulate,
        n_simulations=calibration_simulations,
        seed=seed,
        n_jobs=n_jobs,
    )
    include_scale = bool(config["distance"]["include_log_scale_channel"])
    if include_scale:
        calibration_total = np.sqrt(
            (calibration.dep_values / calibration.dep_scale) ** 2
            + (calibration.marginal_values / calibration.marginal_scale) ** 2
        )
    else:
        calibration_total = calibration.dep_values / calibration.dep_scale

    result = run_smc_abc(
        prior=prior,
        simulate=simulate,
        prep=prep,
        dep_scale=calibration.dep_scale,
        marginal_scale=calibration.marginal_scale,
        calibration_total_distances=calibration_total,
        n_particles=n_particles,
        max_populations=max_populations,
        initial_quantile=initial_quantile,
        epsilon_quantile=epsilon_quantile,
        minimum_acceptance_rate=minimum_acceptance_rate,
        seed=stable_seed(seed, "smc"),
        n_jobs=n_jobs,
        batch_size=batch_size,
        checkpoint_path=checkpoint,
        include_log_scale=include_scale,
        verbose=verbose,
    )
    run_meta = {
        "schema_version": 1,
        "method": method,
        "T": int(T),
        "seed": int(seed),
        "parameter_names": list(PARAMETER_NAMES),
        "prior": config["prior"],
        "distance_config": config["distance"],
        "smc_config": {
            "particles": int(n_particles),
            "max_populations": int(max_populations),
            "initial_quantile": float(initial_quantile),
            "epsilon_quantile": float(epsilon_quantile),
            "minimum_acceptance_rate": float(minimum_acceptance_rate),
            "calibration_simulations": int(calibration_simulations),
            "n_jobs": int(n_jobs),
            "batch_size": int(batch_size),
        },
    }
    if metadata:
        run_meta.update(metadata)
    save_run_metadata(
        metadata_path, run_meta, result,
        ci_level=float(config["simulation_study"]["ci_level"]),
        truth=truth,
    )
    return result


def print_fit_summary(result: SMCResult, truth: np.ndarray | None = None) -> None:
    print("Final SMC population")
    print(f"  populations: {len(result.epsilons)}")
    print(f"  epsilon: {result.epsilons[-1]:.6g}")
    print(f"  acceptance: {result.acceptance_rates[-1]:.4f}")
    print(f"  ESS: {result.ess[-1]:.1f}/{len(result.weights)}")
    mean = np.sum(result.particles * result.weights[:, None], axis=0)
    for j, name in enumerate(PARAMETER_NAMES):
        suffix = "" if truth is None else f" (truth={truth[j]:.6g}, error={mean[j]-truth[j]:+.6g})"
        print(f"  {name}: {mean[j]:.6g}{suffix}")
