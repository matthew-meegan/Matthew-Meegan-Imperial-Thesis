from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from scipy.special import logsumexp

from .discrepancies import calibrated_distance
from .priors import JointPrior
from .utils import (
    atomic_save_npz,
    effective_sample_size,
    stable_seed,
    weighted_quantile,
)


@dataclass
class SMCResult:
    particles: np.ndarray
    z_particles: np.ndarray
    weights: np.ndarray
    distances: np.ndarray
    epsilons: np.ndarray
    acceptance_rates: np.ndarray
    simulations_per_population: np.ndarray
    ess: np.ndarray
    elapsed_seconds: float
    complete: bool
    dep_scale: float
    marginal_scale: float


def _safe_covariance(z: np.ndarray, weights: np.ndarray, multiplier: float = 2.0) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    mean = np.sum(z * w[:, None], axis=0)
    centered = z - mean
    denom = max(1.0 - np.sum(w * w), 1e-8)
    cov = (centered * w[:, None]).T @ centered / denom
    cov *= multiplier
    scale = max(float(np.trace(cov)) / z.shape[1], 1e-6)
    cov += np.eye(z.shape[1]) * (1e-6 * scale + 1e-8)
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.maximum(eigval, 1e-8)
    return (eigvec * eigval) @ eigvec.T


def _log_mixture_density(points: np.ndarray, centres: np.ndarray, weights: np.ndarray,
                         covariance: np.ndarray, chunk: int = 128) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    centres = np.asarray(centres, dtype=float)
    weights = np.asarray(weights, dtype=float)
    inv = np.linalg.inv(covariance)
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise np.linalg.LinAlgError("Proposal covariance is not positive definite")
    d = points.shape[1]
    constant = -0.5 * (d * np.log(2.0 * np.pi) + logdet)
    logw = np.log(np.maximum(weights, 1e-300))
    out = np.empty(points.shape[0])
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        delta = points[start:stop, None, :] - centres[None, :, :]
        quad = np.einsum("bnd,df,bnf->bn", delta, inv, delta, optimize=True)
        out[start:stop] = logsumexp(logw[None, :] + constant - 0.5 * quad, axis=1)
    return out


def _evaluate_one(
    theta: np.ndarray,
    proposal_seed: int,
    simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    prep: dict,
    dep_scale: float,
    marginal_scale: float,
    include_log_scale: bool,
) -> float:
    try:
        rng = np.random.default_rng(proposal_seed)
        x = simulate(theta, rng)
        value = calibrated_distance(
            prep, x, dep_scale=dep_scale, marginal_scale=marginal_scale,
            include_log_scale=include_log_scale,
        )
        return float(value) if np.isfinite(value) else np.inf
    except (FloatingPointError, OverflowError, ValueError, RuntimeError):
        return np.inf


def _evaluate_batch(
    theta: np.ndarray,
    seeds: np.ndarray,
    simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    prep: dict,
    dep_scale: float,
    marginal_scale: float,
    include_log_scale: bool,
    n_jobs: int,
) -> np.ndarray:
    if n_jobs == 1:
        vals = [
            _evaluate_one(theta[i], int(seeds[i]), simulate, prep, dep_scale,
                          marginal_scale, include_log_scale)
            for i in range(len(theta))
        ]
    else:
        vals = Parallel(n_jobs=n_jobs, backend="loky", batch_size="auto")(
            delayed(_evaluate_one)(theta[i], int(seeds[i]), simulate, prep,
                                   dep_scale, marginal_scale, include_log_scale)
            for i in range(len(theta))
        )
    return np.asarray(vals, dtype=float)


def _save_checkpoint(
    path: Path,
    z: np.ndarray,
    theta: np.ndarray,
    weights: np.ndarray,
    distances: np.ndarray,
    epsilons: list[float],
    acceptance_rates: list[float],
    simulations: list[int],
    ess_history: list[float],
    dep_scale: float,
    marginal_scale: float,
    rng: np.random.Generator,
    elapsed_seconds: float,
    complete: bool,
) -> None:
    atomic_save_npz(
        path,
        z_particles=z,
        particles=theta,
        weights=weights,
        distances=distances,
        epsilons=np.asarray(epsilons),
        acceptance_rates=np.asarray(acceptance_rates),
        simulations_per_population=np.asarray(simulations, dtype=int),
        ess=np.asarray(ess_history),
        dep_scale=np.asarray(dep_scale),
        marginal_scale=np.asarray(marginal_scale),
        rng_state=np.asarray(json.dumps(rng.bit_generator.state)),
        elapsed_seconds=np.asarray(elapsed_seconds),
        complete=np.asarray(bool(complete)),
    )


def _save_partial_population(
    path: Path,
    population: int,
    epsilon: float,
    accepted_z: list[np.ndarray],
    accepted_theta: list[np.ndarray],
    accepted_dist: list[float],
    n_simulated: int,
    rng: np.random.Generator,
    elapsed_seconds: float,
) -> None:
    dim = len(accepted_z[0]) if accepted_z else 0
    atomic_save_npz(
        path,
        population=np.asarray(int(population)),
        epsilon=np.asarray(float(epsilon)),
        accepted_z=(np.asarray(accepted_z, dtype=float) if accepted_z else np.empty((0, dim))),
        accepted_theta=(np.asarray(accepted_theta, dtype=float) if accepted_theta else np.empty((0, dim))),
        accepted_dist=np.asarray(accepted_dist, dtype=float),
        n_simulated=np.asarray(int(n_simulated)),
        rng_state=np.asarray(json.dumps(rng.bit_generator.state)),
        elapsed_seconds=np.asarray(float(elapsed_seconds)),
    )


def load_smc_result(path: str | Path) -> SMCResult:
    with np.load(path, allow_pickle=False) as f:
        return SMCResult(
            particles=f["particles"],
            z_particles=f["z_particles"],
            weights=f["weights"],
            distances=f["distances"],
            epsilons=f["epsilons"],
            acceptance_rates=f["acceptance_rates"],
            simulations_per_population=f["simulations_per_population"],
            ess=f["ess"],
            elapsed_seconds=float(f["elapsed_seconds"]),
            complete=bool(f["complete"]),
            dep_scale=float(f["dep_scale"]),
            marginal_scale=float(f["marginal_scale"]),
        )


def run_smc_abc(
    prior: JointPrior,
    simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    prep: dict,
    dep_scale: float,
    marginal_scale: float,
    calibration_total_distances: np.ndarray,
    n_particles: int,
    max_populations: int,
    initial_quantile: float,
    epsilon_quantile: float,
    minimum_acceptance_rate: float,
    seed: int,
    n_jobs: int,
    batch_size: int,
    checkpoint_path: str | Path,
    include_log_scale: bool = True,
    max_simulations_per_population: int = 2_000_000,
    partial_checkpoint_every_batches: int = 20,
    verbose: bool = True,
) -> SMCResult:
    """ABC population Monte Carlo in an unconstrained parameterisation.

    The algorithm targets successive ABC posteriors with decreasing hard
    tolerances. Importance weights follow Beaumont et al. (2009). Bounded
    parameters are transformed to R, and the target prior density includes the
    corresponding Jacobian.
    """
    checkpoint_path = Path(checkpoint_path)
    partial_path = checkpoint_path.with_name(checkpoint_path.stem + "_partial.npz")
    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    z_prev: np.ndarray | None = None
    theta_prev: np.ndarray | None = None
    w_prev: np.ndarray | None = None
    d_prev: np.ndarray | None = None
    epsilons: list[float] = []
    acceptance_rates: list[float] = []
    simulations_history: list[int] = []
    ess_history: list[float] = []
    elapsed_before = 0.0

    if checkpoint_path.exists():
        with np.load(checkpoint_path, allow_pickle=False) as f:
            if bool(f["complete"]):
                partial_path.unlink(missing_ok=True)
                return load_smc_result(checkpoint_path)
            z_prev = f["z_particles"]
            theta_prev = f["particles"]
            w_prev = f["weights"]
            d_prev = f["distances"]
            epsilons = f["epsilons"].astype(float).tolist()
            acceptance_rates = f["acceptance_rates"].astype(float).tolist()
            simulations_history = f["simulations_per_population"].astype(int).tolist()
            ess_history = f["ess"].astype(float).tolist()
            elapsed_before = float(f["elapsed_seconds"])
            rng.bit_generator.state = json.loads(str(f["rng_state"]))
        if verbose:
            print(f"[resume] {checkpoint_path}: {len(epsilons)} populations complete", flush=True)

    if z_prev is None:
        calibration_total_distances = np.asarray(calibration_total_distances, dtype=float)
        finite = calibration_total_distances[np.isfinite(calibration_total_distances)]
        if len(finite) < 20:
            raise RuntimeError("Insufficient finite calibration distances")
        epsilon = float(np.quantile(finite, initial_quantile))
        population_start = 0
    else:
        population_start = len(epsilons)
        epsilon = float(weighted_quantile(d_prev, epsilon_quantile, w_prev))

    partial_population: int | None = None
    partial_epsilon: float | None = None
    partial_z = np.empty((0, prior.dim), dtype=float)
    partial_theta = np.empty((0, prior.dim), dtype=float)
    partial_dist = np.empty(0, dtype=float)
    partial_n_simulated = 0
    if partial_path.exists():
        with np.load(partial_path, allow_pickle=False) as f:
            partial_population = int(f["population"])
            partial_epsilon = float(f["epsilon"])
            partial_z = f["accepted_z"]
            partial_theta = f["accepted_theta"]
            partial_dist = f["accepted_dist"]
            partial_n_simulated = int(f["n_simulated"])
            rng.bit_generator.state = json.loads(str(f["rng_state"]))
            elapsed_before = float(f["elapsed_seconds"])
            start_time = time.perf_counter()
        if partial_population != population_start:
            raise RuntimeError(
                f"Partial checkpoint population {partial_population} does not match "
                f"next completed population {population_start}"
            )
        if verbose:
            print(
                f"[resume partial] population {partial_population + 1}: "
                f"{len(partial_theta)} accepted after {partial_n_simulated} simulations",
                flush=True,
            )

    for population in range(population_start, max_populations):
        if population > 0 and z_prev is not None:
            epsilon = min(epsilon, float(weighted_quantile(d_prev, epsilon_quantile, w_prev)))
        if verbose:
            print(f"[population {population + 1}/{max_populations}] epsilon={epsilon:.6g}", flush=True)

        if partial_population == population:
            epsilon = float(partial_epsilon)
            accepted_z = [row.copy() for row in partial_z]
            accepted_theta = [row.copy() for row in partial_theta]
            accepted_dist = partial_dist.astype(float).tolist()
            n_simulated = int(partial_n_simulated)
        else:
            accepted_z: list[np.ndarray] = []
            accepted_theta: list[np.ndarray] = []
            accepted_dist: list[float] = []
            n_simulated = 0
        batch_counter = 0

        if population == 0 and z_prev is None:
            proposal_cov = None
        else:
            assert z_prev is not None and w_prev is not None
            proposal_cov = _safe_covariance(z_prev, w_prev)
            proposal_chol = np.linalg.cholesky(proposal_cov)

        while len(accepted_theta) < n_particles:
            if n_simulated >= max_simulations_per_population:
                raise RuntimeError(
                    f"Population {population} exceeded {max_simulations_per_population} simulations"
                )
            need = n_particles - len(accepted_theta)
            b = max(batch_size, min(4 * batch_size, 4 * need))
            if population == 0 and z_prev is None:
                theta_batch = prior.sample(rng, size=b)
                z_batch = prior.to_z(theta_batch)
            else:
                assert z_prev is not None and w_prev is not None and proposal_cov is not None
                ancestors = rng.choice(len(z_prev), size=b, replace=True, p=w_prev)
                noise = rng.normal(size=(b, prior.dim)) @ proposal_chol.T
                z_batch = z_prev[ancestors] + noise
                theta_batch = prior.from_z(z_batch)
            seeds = rng.integers(0, 2**63 - 1, size=b, dtype=np.int64)
            distances = _evaluate_batch(
                theta_batch, seeds, simulate, prep, dep_scale, marginal_scale,
                include_log_scale, n_jobs,
            )
            n_simulated += b
            keep = np.flatnonzero(distances <= epsilon)
            for idx in keep[:need]:
                accepted_z.append(z_batch[idx])
                accepted_theta.append(theta_batch[idx])
                accepted_dist.append(float(distances[idx]))
            batch_counter += 1
            if (
                partial_checkpoint_every_batches > 0
                and batch_counter % partial_checkpoint_every_batches == 0
                and len(accepted_theta) < n_particles
            ):
                _save_partial_population(
                    partial_path, population, epsilon, accepted_z, accepted_theta,
                    accepted_dist, n_simulated, rng,
                    elapsed_before + time.perf_counter() - start_time,
                )

            if verbose and n_simulated % max(10 * batch_size, 1) == 0:
                print(
                    f"  accepted={len(accepted_theta)}/{n_particles}, simulated={n_simulated}, "
                    f"rate={len(accepted_theta) / n_simulated:.4f}", flush=True,
                )

        z = np.asarray(accepted_z, dtype=float)
        theta = np.asarray(accepted_theta, dtype=float)
        distances = np.asarray(accepted_dist, dtype=float)
        acceptance_rate = n_particles / n_simulated

        if population == 0 and z_prev is None:
            weights = np.full(n_particles, 1.0 / n_particles)
        else:
            assert z_prev is not None and w_prev is not None and proposal_cov is not None
            log_target = prior.logpdf_z(z)
            log_proposal = _log_mixture_density(z, z_prev, w_prev, proposal_cov)
            log_weights = log_target - log_proposal
            log_weights -= logsumexp(log_weights)
            weights = np.exp(log_weights)

        epsilons.append(float(epsilon))
        acceptance_rates.append(float(acceptance_rate))
        simulations_history.append(int(n_simulated))
        ess_history.append(effective_sample_size(weights))
        elapsed = elapsed_before + time.perf_counter() - start_time

        z_prev, theta_prev, w_prev, d_prev = z, theta, weights, distances
        _save_checkpoint(
            checkpoint_path, z, theta, weights, distances, epsilons,
            acceptance_rates, simulations_history, ess_history, dep_scale,
            marginal_scale, rng, elapsed, complete=False,
        )
        partial_path.unlink(missing_ok=True)
        partial_population = None

        if verbose:
            print(
                f"  done: rate={acceptance_rate:.4f}, ESS={ess_history[-1]:.1f}, "
                f"distance median={np.median(distances):.6g}", flush=True,
            )

        if population >= 2 and acceptance_rate < minimum_acceptance_rate:
            if verbose:
                print("[stop] acceptance rate reached configured floor", flush=True)
            break
        if len(epsilons) >= 3:
            improvement = (epsilons[-2] - epsilons[-1]) / max(abs(epsilons[-2]), 1e-12)
            if improvement < 0.005 and acceptance_rate < 0.05:
                if verbose:
                    print("[stop] tolerance has stabilised with low acceptance", flush=True)
                break
        epsilon = float(weighted_quantile(distances, epsilon_quantile, weights))

    assert z_prev is not None and theta_prev is not None and w_prev is not None and d_prev is not None
    elapsed = elapsed_before + time.perf_counter() - start_time
    _save_checkpoint(
        checkpoint_path, z_prev, theta_prev, w_prev, d_prev, epsilons,
        acceptance_rates, simulations_history, ess_history, dep_scale,
        marginal_scale, rng, elapsed, complete=True,
    )
    partial_path.unlink(missing_ok=True)
    return load_smc_result(checkpoint_path)
