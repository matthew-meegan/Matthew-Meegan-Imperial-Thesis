from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .models import SVParameters, validate_sv_parameters
from .utils import systematic_resample


LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class FilterResult:
    loglik: float
    particles: np.ndarray
    weights: np.ndarray


def _observation_logweights(y: float, h: np.ndarray) -> np.ndarray:
    h_clip = np.clip(h, -40.0, 40.0)
    return -0.5 * (LOG_2PI + h_clip + y * y * np.exp(-h_clip))


def bootstrap_particle_filter(
    y: np.ndarray,
    theta: np.ndarray,
    n_particles: int,
    rng: np.random.Generator,
    initial_particles: np.ndarray | None = None,
    initial_weights: np.ndarray | None = None,
    resample_threshold: float = 0.5,
    return_incremental: bool = False,
) -> FilterResult | tuple[FilterResult, np.ndarray]:
    validate_sv_parameters(theta)
    p = SVParameters.from_array(theta)
    y = np.asarray(y, dtype=float)
    n_particles = int(n_particles)
    if initial_particles is None:
        h = rng.normal(p.stationary_mean, math.sqrt(p.stationary_variance), size=n_particles)
        w = np.full(n_particles, 1.0 / n_particles)
    else:
        h = np.asarray(initial_particles, dtype=float).copy()
        if len(h) != n_particles:
            raise ValueError("initial_particles length must equal n_particles")
        if initial_weights is None:
            w = np.full(n_particles, 1.0 / n_particles)
        else:
            w = np.asarray(initial_weights, dtype=float).copy()
            w /= w.sum()

    loglik = 0.0
    increments = np.empty(len(y), dtype=float)
    for t, obs in enumerate(y):
        if t > 0 or initial_particles is not None:
            # Resample before propagation when the previous cloud degenerates.
            ess = 1.0 / np.sum(w * w)
            if ess < resample_threshold * n_particles:
                idx = systematic_resample(w, rng)
                h = h[idx]
                w.fill(1.0 / n_particles)
            h = p.pi + p.phi * h + p.sigma_eta * rng.normal(size=n_particles)
        logw = np.log(np.maximum(w, 1e-300)) + _observation_logweights(float(obs), h)
        inc = float(logsumexp(logw))
        loglik += inc
        increments[t] = inc
        w = np.exp(logw - inc)
    result = FilterResult(loglik=loglik, particles=h, weights=w)
    return (result, increments) if return_incremental else result


def predictive_logscore_mixture(
    train: np.ndarray,
    test: np.ndarray,
    posterior_theta: np.ndarray,
    posterior_weights: np.ndarray,
    n_filter_particles: int,
    seed: int,
) -> dict:
    """Sequential held-out log score for a posterior mixture of SV models."""
    theta = np.asarray(posterior_theta, dtype=float)
    model_w = np.asarray(posterior_weights, dtype=float)
    model_w /= model_w.sum()
    rng_master = np.random.default_rng(seed)
    filters: list[FilterResult] = []
    rngs: list[np.random.Generator] = []
    for i in range(len(theta)):
        rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
        filters.append(bootstrap_particle_filter(train, theta[i], n_filter_particles, rng))
        rngs.append(rng)

    cumulative = 0.0
    incremental_scores = np.empty(len(test))
    predicted_variance = np.empty(len(test))
    current_weights = model_w.copy()

    for t, obs in enumerate(test):
        model_logpred = np.empty(len(theta))
        model_var = np.empty(len(theta))
        next_filters: list[FilterResult] = []
        for i, th in enumerate(theta):
            p = SVParameters.from_array(th)
            f = filters[i]
            idx = systematic_resample(f.weights, rngs[i], n_filter_particles)
            h_prev = f.particles[idx]
            h_next = p.pi + p.phi * h_prev + p.sigma_eta * rngs[i].normal(size=n_filter_particles)
            log_obs = _observation_logweights(float(obs), h_next)
            inc = float(logsumexp(log_obs) - math.log(n_filter_particles))
            w_next = np.exp(log_obs - logsumexp(log_obs))
            model_logpred[i] = inc
            model_var[i] = float(np.mean(np.exp(np.clip(h_next, -40.0, 40.0))))
            next_filters.append(FilterResult(inc, h_next, w_next))
        log_mix_terms = np.log(np.maximum(current_weights, 1e-300)) + model_logpred
        mix_inc = float(logsumexp(log_mix_terms))
        incremental_scores[t] = mix_inc
        cumulative += mix_inc
        predicted_variance[t] = float(np.sum(current_weights * model_var))
        current_weights = np.exp(log_mix_terms - mix_inc)
        filters = next_filters

    return {
        "total_log_score": float(cumulative),
        "mean_log_score": float(np.mean(incremental_scores)),
        "incremental_log_scores": incremental_scores,
        "predicted_variance": predicted_variance,
        "final_model_weights": current_weights,
    }
