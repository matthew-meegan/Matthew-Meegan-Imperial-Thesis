from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew

from .models import simulate_sv
from .utils import autocorrelation


FEATURE_LAGS = (1, 5, 10, 20)


def series_features(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    abs_acf = autocorrelation(np.abs(x), FEATURE_LAGS)
    sq_acf = autocorrelation(x * x, FEATURE_LAGS)
    out: dict[str, float] = {
        "mean": float(np.mean(x)),
        "sd": float(np.std(x)),
        "skew": float(skew(x, bias=False)),
        "excess_kurtosis": float(kurtosis(x, fisher=True, bias=False)),
        "q01": float(np.quantile(x, 0.01)),
        "q05": float(np.quantile(x, 0.05)),
        "q95": float(np.quantile(x, 0.95)),
        "q99": float(np.quantile(x, 0.99)),
    }
    for lag, val in zip(FEATURE_LAGS, abs_acf):
        out[f"acf_abs_{lag}"] = float(val)
    for lag, val in zip(FEATURE_LAGS, sq_acf):
        out[f"acf_sq_{lag}"] = float(val)
    return out


def posterior_predictive_features(
    posterior_theta: np.ndarray,
    posterior_weights: np.ndarray,
    T: int,
    n_draws: int,
    seed: int,
    burn_in: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = np.asarray(posterior_weights, dtype=float)
    weights /= weights.sum()
    idx = rng.choice(len(posterior_theta), size=n_draws, replace=True, p=weights)
    feature_rows: list[dict[str, float]] = []
    draws = np.empty((n_draws, T), dtype=float)
    for i, j in enumerate(idx):
        draws[i] = simulate_sv(posterior_theta[j], T, rng, burn_in=burn_in)
        feature_rows.append(series_features(draws[i]))
    keys = tuple(feature_rows[0])
    features = {k: np.asarray([row[k] for row in feature_rows]) for k in keys}
    return features, draws


def ppc_summary(observed: np.ndarray, predictive_features: dict[str, np.ndarray]) -> dict[str, Any]:
    obs = series_features(observed)
    out: dict[str, Any] = {}
    for key, obs_value in obs.items():
        values = predictive_features[key]
        lo, med, hi = np.quantile(values, [0.05, 0.5, 0.95])
        out[key] = {
            "observed": float(obs_value),
            "predictive_q05": float(lo),
            "predictive_median": float(med),
            "predictive_q95": float(hi),
            "inside_90pct": bool(lo <= obs_value <= hi),
            "two_sided_ppp": float(min(1.0, 2.0 * min(
                np.mean(values <= obs_value), np.mean(values >= obs_value)
            ))),
        }
    return out
