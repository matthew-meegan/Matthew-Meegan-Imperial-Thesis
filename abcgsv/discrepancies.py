from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import dcor
except ImportError:  # pragma: no cover - environment.yml installs it
    dcor = None


METHODS = ("L0", "L1-sq", "L1-abs", "L2", "L2-energy", "auto-dcov", "wass-sliced")


def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    s = float(np.std(x))
    if not np.isfinite(s) or s <= 1e-14:
        return x - np.mean(x)
    return (x - np.mean(x)) / s


def log_rms(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=float)
    return float(0.5 * np.log(np.mean(x * x) + eps))


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("Smoothing window must be odd")
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def log_periodogram_feature(x: np.ndarray, smooth_window: int = 7, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    power = np.abs(np.fft.rfft(x)) ** 2 / len(x)
    power = power[1:]
    return np.log(moving_average(power, smooth_window) + eps)


def _transformed_standardized(x: np.ndarray, method: str) -> np.ndarray:
    x_std = standardize(x)
    if method == "L0":
        return x_std
    if method == "L1-sq":
        return standardize(x_std * x_std)
    if method == "L1-abs":
        return standardize(np.abs(x_std))
    raise ValueError(method)


def _sigma_j(x: np.ndarray, lag: int, grid: np.ndarray) -> np.ndarray:
    xt = x[lag:]
    xl = x[:-lag]
    a = np.exp(1j * np.outer(xt, grid))
    b = np.exp(1j * np.outer(xl, grid))
    joint = a.T @ b / len(xt)
    return joint - np.outer(a.mean(axis=0), b.mean(axis=0))


def _bartlett_weights(lags: tuple[int, ...]) -> np.ndarray:
    L = max(lags)
    return np.asarray([1.0 - lag / (L + 1.0) for lag in lags], dtype=float)


def _delay_embed(x: np.ndarray, dim: int) -> np.ndarray:
    x = standardize(x)
    if len(x) <= dim:
        raise ValueError("Series is too short for delay embedding")
    return np.column_stack([x[dim - 1 - j: len(x) - j] for j in range(dim)])


def _projection_matrix(dim: int, n_proj: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n_proj, dim))
    norms = np.linalg.norm(p, axis=1, keepdims=True)
    return p / np.maximum(norms, 1e-12)


def _dcov_sqr_fast(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if dcor is not None:
        # The unbiased estimator can be negative near independence; retaining that
        # sign is correct because profiles are compared before squaring differences.
        return float(dcor.u_distance_covariance_sqr(x, y, method="mergesort"))
    # Small exact fallback for tests and emergency diagnostics. Production runs at
    # T=2000 deliberately require dcor's O(n log n) implementation.
    n = len(x)
    if n > 600:
        raise RuntimeError(
            "dcor is required for auto-dCov when n>600; install environment.yml"
        )
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    a_row = a.sum(axis=1)
    b_row = b.sum(axis=1)
    s1 = float(np.sum(a * b))
    s2 = float(a_row.sum() * b_row.sum())
    s3 = float(np.dot(a_row, b_row))
    return float((s1 - 2.0 * s3 / (n - 2) + s2 / ((n - 1) * (n - 2))) / (n * (n - 3)))


def auto_dcov_profile(x: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    x = standardize(x)
    return np.asarray([_dcov_sqr_fast(x[lag:], x[:-lag]) for lag in lags], dtype=float)


def prepare_observed(method: str, x_obs: np.ndarray, config: dict[str, Any],
                     projection_seed: int = 117) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"Unknown discrepancy {method}")
    x_obs = np.asarray(x_obs, dtype=float)
    dcfg = config["distance"]
    lags = tuple(int(j) for j in dcfg["lags"])
    prep: dict[str, Any] = {
        "method": method,
        "lags": lags,
        "scale_obs": log_rms(x_obs),
    }

    if method in ("L0", "L1-sq", "L1-abs"):
        transformed = _transformed_standardized(x_obs, method)
        prep["feature_obs"] = log_periodogram_feature(
            transformed, int(dcfg["periodogram_smooth_window"])
        )
        prep["smooth_window"] = int(dcfg["periodogram_smooth_window"])

    elif method in ("L2", "L2-energy"):
        x = standardize(x_obs)
        grid = np.linspace(
            -float(dcfg["ecf_grid_max"]),
            float(dcfg["ecf_grid_max"]),
            int(dcfg["ecf_n_grid"]),
        )
        arg_w = np.exp(-0.5 * (grid / float(dcfg["ecf_weight_scale"])) ** 2)
        weight_grid = np.outer(arg_w, arg_w)
        sigma_obs = np.stack([_sigma_j(x, lag, grid) for lag in lags], axis=0)
        prep.update({
            "grid": grid,
            "weight_grid": weight_grid,
            "lag_weights": _bartlett_weights(lags),
        })
        if method == "L2":
            prep["sigma_obs"] = sigma_obs
        else:
            prep["energy_obs"] = np.asarray([
                np.sum(weight_grid * np.abs(s) ** 2) for s in sigma_obs
            ], dtype=float)

    elif method == "auto-dcov":
        prep["profile_obs"] = auto_dcov_profile(x_obs, lags)
        prep["lag_weights"] = _bartlett_weights(lags)

    elif method == "wass-sliced":
        dim = int(dcfg["wasserstein_embedding_dim"])
        n_proj = int(dcfg["wasserstein_projections"])
        projections = _projection_matrix(dim, n_proj, projection_seed)
        emb = _delay_embed(x_obs, dim)
        prep.update({
            "embedding_dim": dim,
            "projections": projections,
            "projected_obs": np.sort(emb @ projections.T, axis=0),
        })
    return prep


def dependence_distance(prep: dict[str, Any], x_sim: np.ndarray) -> float:
    method = prep["method"]
    x_sim = np.asarray(x_sim, dtype=float)

    if method in ("L0", "L1-sq", "L1-abs"):
        transformed = _transformed_standardized(x_sim, method)
        f = log_periodogram_feature(transformed, prep["smooth_window"])
        m = min(len(f), len(prep["feature_obs"]))
        return float(np.sqrt(np.mean((f[:m] - prep["feature_obs"][:m]) ** 2)))

    if method in ("L2", "L2-energy"):
        x = standardize(x_sim)
        sigmas = np.stack([_sigma_j(x, lag, prep["grid"]) for lag in prep["lags"]], axis=0)
        w = prep["lag_weights"]
        if method == "L2":
            per_lag = np.asarray([
                np.sum(prep["weight_grid"] * np.abs(prep["sigma_obs"][j] - sigmas[j]) ** 2)
                for j in range(len(w))
            ])
        else:
            energy = np.asarray([
                np.sum(prep["weight_grid"] * np.abs(s) ** 2) for s in sigmas
            ])
            per_lag = (prep["energy_obs"] - energy) ** 2
        return float(np.sum(w * per_lag) / np.sum(w))

    if method == "auto-dcov":
        profile = auto_dcov_profile(x_sim, prep["lags"])
        w = prep["lag_weights"]
        return float(np.sum(w * (prep["profile_obs"] - profile) ** 2) / np.sum(w))

    if method == "wass-sliced":
        emb = _delay_embed(x_sim, prep["embedding_dim"])
        projected = np.sort(emb @ prep["projections"].T, axis=0)
        obs = prep["projected_obs"]
        if projected.shape[0] == obs.shape[0]:
            return float(np.mean(np.abs(projected - obs)))
        # General quantile interpolation fallback for unequal lengths.
        q = np.linspace(0.0, 1.0, min(len(projected), len(obs)))
        total = 0.0
        for j in range(projected.shape[1]):
            a = np.quantile(projected[:, j], q)
            b = np.quantile(obs[:, j], q)
            total += np.mean(np.abs(a - b))
        return float(total / projected.shape[1])

    raise ValueError(method)


def distance_components(prep: dict[str, Any], x_sim: np.ndarray) -> tuple[float, float]:
    dep = dependence_distance(prep, x_sim)
    scale = abs(log_rms(x_sim) - prep["scale_obs"])
    return float(dep), float(scale)


def calibrated_distance(prep: dict[str, Any], x_sim: np.ndarray,
                        dep_scale: float, marginal_scale: float,
                        include_log_scale: bool = True) -> float:
    dep, marginal = distance_components(prep, x_sim)
    dep_term = dep / max(float(dep_scale), 1e-12)
    if not include_log_scale:
        return float(dep_term)
    scale_term = marginal / max(float(marginal_scale), 1e-12)
    return float(math.sqrt(dep_term * dep_term + scale_term * scale_term))
