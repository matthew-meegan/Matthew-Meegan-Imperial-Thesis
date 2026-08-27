from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .priors import JointPrior
from .sv_particle_filter import bootstrap_particle_filter
from .utils import atomic_save_npz, stable_seed


def _proposal_covariance(samples: np.ndarray, initial: np.ndarray) -> np.ndarray:
    if len(samples) < 20:
        return initial
    empirical = np.cov(samples.T)
    d = samples.shape[1]
    cov = (2.38 ** 2 / d) * empirical
    scale = max(float(np.trace(cov)) / d, 1e-6)
    cov += np.eye(d) * (1e-5 * scale + 1e-8)
    eig, vec = np.linalg.eigh(cov)
    eig = np.maximum(eig, 1e-8)
    return (vec * eig) @ vec.T


def run_pmmh(
    y: np.ndarray,
    prior: JointPrior,
    iterations: int,
    n_filter_particles: int,
    seed: int,
    checkpoint_path: str | Path,
    adapt_start: int = 1000,
    initial_proposal_sd: np.ndarray | None = None,
    initial_theta: np.ndarray | None = None,
    verbose_every: int = 100,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    d = prior.dim
    initial_proposal_sd = (
        np.asarray(initial_proposal_sd, dtype=float)
        if initial_proposal_sd is not None else np.asarray([0.08, 0.18, 0.15])
    )
    initial_cov = np.diag(initial_proposal_sd ** 2)
    start = 0
    z_chain = np.empty((iterations, d))
    theta_chain = np.empty((iterations, d))
    loglik_chain = np.empty(iterations)
    accepted = np.zeros(iterations, dtype=bool)
    elapsed_before = 0.0

    if checkpoint_path.exists():
        with np.load(checkpoint_path, allow_pickle=False) as f:
            complete = bool(f["complete"])
            old_n = len(f["loglik"])
            if complete and old_n >= iterations:
                return {k: f[k] for k in f.files}
            start = old_n
            z_chain[:start] = f["z"]
            theta_chain[:start] = f["theta"]
            loglik_chain[:start] = f["loglik"]
            accepted[:start] = f["accepted"]
            rng.bit_generator.state = json.loads(str(f["rng_state"]))
            elapsed_before = float(f["elapsed_seconds"])
        print(f"[resume PMMH] iteration {start}", flush=True)

    if start == 0:
        theta_current = (
            prior.sample(rng, 1)[0]
            if initial_theta is None
            else np.asarray(initial_theta, dtype=float).copy()
        )
        if not np.isfinite(prior.logpdf_theta(theta_current)):
            raise ValueError("initial_theta lies outside the configured prior support")
        z_current = prior.to_z(theta_current)
        pf_rng = np.random.default_rng(rng.integers(0, 2**63 - 1))
        loglik_current = bootstrap_particle_filter(y, theta_current, n_filter_particles, pf_rng).loglik
        logpost_current = float(prior.logpdf_z(z_current) + loglik_current)
    else:
        z_current = z_chain[start - 1].copy()
        theta_current = theta_chain[start - 1].copy()
        loglik_current = float(loglik_chain[start - 1])
        logpost_current = float(prior.logpdf_z(z_current) + loglik_current)

    wall_start = time.perf_counter()
    for i in range(start, iterations):
        if i < adapt_start:
            cov = initial_cov
        else:
            adapt_samples = z_chain[max(0, adapt_start // 2):i]
            cov = _proposal_covariance(adapt_samples, initial_cov)
        proposal = z_current + rng.multivariate_normal(np.zeros(d), cov)
        theta_prop = prior.from_z(proposal)
        pf_rng = np.random.default_rng(rng.integers(0, 2**63 - 1))
        try:
            loglik_prop = bootstrap_particle_filter(y, theta_prop, n_filter_particles, pf_rng).loglik
            logpost_prop = float(prior.logpdf_z(proposal) + loglik_prop)
        except (ValueError, FloatingPointError, OverflowError):
            loglik_prop = -np.inf
            logpost_prop = -np.inf
        if np.log(rng.random()) < logpost_prop - logpost_current:
            z_current = proposal
            theta_current = theta_prop
            loglik_current = loglik_prop
            logpost_current = logpost_prop
            accepted[i] = True
        z_chain[i] = z_current
        theta_chain[i] = theta_current
        loglik_chain[i] = loglik_current

        if (i + 1) % verbose_every == 0 or i + 1 == iterations:
            elapsed = elapsed_before + time.perf_counter() - wall_start
            atomic_save_npz(
                checkpoint_path,
                z=z_chain[:i + 1],
                theta=theta_chain[:i + 1],
                loglik=loglik_chain[:i + 1],
                accepted=accepted[:i + 1],
                rng_state=np.asarray(json.dumps(rng.bit_generator.state)),
                elapsed_seconds=np.asarray(elapsed),
                complete=np.asarray(i + 1 == iterations),
            )
            rate = accepted[max(0, i - 999):i + 1].mean()
            print(f"PMMH {i+1}/{iterations}, recent acceptance={rate:.3f}, loglik={loglik_current:.2f}", flush=True)

    return {
        "z": z_chain,
        "theta": theta_chain,
        "loglik": loglik_chain,
        "accepted": accepted,
        "elapsed_seconds": elapsed_before + time.perf_counter() - wall_start,
        "complete": True,
    }
