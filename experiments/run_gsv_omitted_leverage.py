#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import math

import numpy as np

from abcgsv.discrepancies import (
    METHODS,
    _sigma_j,
    standardize,
)
from abcgsv.models import (
    SVParameters,
    simulate_sv,
)
from abcgsv.utils import (
    atomic_save_npz,
    atomic_write_json,
    load_config,
    project_root,
    stable_seed,
    weighted_quantile,
)
from abcgsv.workflows import (
    print_fit_summary,
    run_sv_fit,
)


LEVERAGE_RHO = -0.6
N_DATASETS = 10
LEVERAGE_LAGS = (1, 2, 5, 10)


def simulate_leverage_sv(
    theta: np.ndarray,
    T: int,
    rng: np.random.Generator,
    rho: float,
    burn_in: int,
) -> np.ndarray:
    """SV with Corr(epsilon_t, eta_{t+1}) = rho.

    A negative rho produces the leverage effect:
    negative return shocks predict larger future volatility shocks.
    """
    p = SVParameters.from_array(np.asarray(theta, dtype=float))

    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie in (-1,1)")

    n = int(T) + int(burn_in)

    h = np.empty(n, dtype=float)
    y = np.empty(n, dtype=float)

    h[0] = rng.normal(
        p.stationary_mean,
        math.sqrt(p.stationary_variance),
    )

    eps = rng.normal(size=n)
    z = rng.normal(size=n)

    # eta_t is correlated with epsilon_{t-1}.
    eta = np.empty(n, dtype=float)
    eta[0] = z[0]

    s = math.sqrt(1.0 - rho * rho)
    eta[1:] = rho * eps[:-1] + s * z[1:]

    y[0] = (
        math.exp(np.clip(h[0], -40.0, 40.0) / 2.0)
        * eps[0]
    )

    for t in range(1, n):
        h[t] = (
            p.pi
            + p.phi * h[t - 1]
            + p.sigma_eta * eta[t]
        )

        y[t] = (
            math.exp(np.clip(h[t], -40.0, 40.0) / 2.0)
            * eps[t]
        )

    return y[burn_in:]


def leverage_statistic(
    x: np.ndarray,
    lags=LEVERAGE_LAGS,
) -> np.ndarray:
    """Corr(Y_t, Y_{t+j}^2), j>0."""
    x = np.asarray(x, dtype=float)

    out = []

    for lag in lags:
        a = x[:-lag]
        b = x[lag:] ** 2

        if np.std(a) <= 1e-14 or np.std(b) <= 1e-14:
            out.append(np.nan)
        else:
            out.append(float(np.corrcoef(a, b)[0, 1]))

    return np.asarray(out, dtype=float)


def ecf_surfaces(
    x: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    dcfg = cfg["distance"]

    lags = tuple(int(x) for x in dcfg["lags"])

    grid = np.linspace(
        -float(dcfg["ecf_grid_max"]),
        float(dcfg["ecf_grid_max"]),
        int(dcfg["ecf_n_grid"]),
    )

    z = standardize(x)

    sigma = np.stack(
        [_sigma_j(z, lag, grid) for lag in lags],
        axis=0,
    )

    return grid, sigma


def decode_index(index: int) -> tuple[str, int]:
    if not 0 <= index < len(METHODS) * N_DATASETS:
        raise ValueError(index)

    method_index, dataset_index = divmod(
        index,
        N_DATASETS,
    )

    return METHODS[method_index], dataset_index


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)

    # Optional overrides make smoke-testing possible.
    parser.add_argument("--T", type=int, default=None)
    parser.add_argument("--particles", type=int, default=None)
    parser.add_argument("--max-populations", type=int, default=None)
    parser.add_argument(
        "--calibration-simulations",
        type=int,
        default=None,
    )
    parser.add_argument("--ppc-draws", type=int, default=100)

    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))

    method, dataset_index = decode_index(args.index)

    scfg = cfg["simulation_study"]

    T = int(args.T or scfg["T"])

    n_particles = int(
        args.particles or scfg["particles"]
    )

    max_populations = int(
        args.max_populations or scfg["max_populations"]
    )

    calibration_simulations = int(
        args.calibration_simulations
        or cfg["distance"]["calibration_simulations"]
    )

    truth = np.asarray(
        [
            cfg["model"]["truth"]["pi"],
            cfg["model"]["truth"]["phi"],
            cfg["model"]["truth"]["sigma_eta"],
        ],
        dtype=float,
    )

    burn_in = int(cfg["model"]["burn_in"])

    # Same misspecified observed dataset for every method.
    observed_seed = stable_seed(
        20260811,
        "omitted-leverage-observed",
        dataset_index,
    )

    x_obs = simulate_leverage_sv(
        theta=truth,
        T=T,
        rng=np.random.default_rng(observed_seed),
        rho=LEVERAGE_RHO,
        burn_in=burn_in,
    )

    # Same calibration/SMC seed across methods for a dataset.
    fit_seed = stable_seed(
        20260811,
        "omitted-leverage-fit",
        dataset_index,
    )

    out = (
        project_root()
        / "results"
        / "gsv_omitted_leverage"
        / method
        / f"dataset_{dataset_index:02d}"
    )

    # IMPORTANT:
    # run_sv_fit internally simulates the ordinary symmetric GSV
    # model (rho=0). Therefore the fitted model is deliberately
    # misspecified relative to x_obs.
    result = run_sv_fit(
        x_obs=x_obs,
        method=method,
        config=cfg,
        output_dir=out,
        seed=fit_seed,
        n_particles=n_particles,
        max_populations=max_populations,
        initial_quantile=float(
            scfg["initial_quantile"]
        ),
        epsilon_quantile=float(
            scfg["epsilon_quantile"]
        ),
        minimum_acceptance_rate=float(
            scfg["minimum_acceptance_rate"]
        ),
        calibration_simulations=
            calibration_simulations,
        n_jobs=int(
            args.n_jobs or cfg["parallel"]["n_jobs"]
        ),
        batch_size=int(cfg["parallel"]["batch_size"]),

        # Do NOT pass truth here: under misspecification
        # these are generating values, not a correctly
        # specified inferential truth.
        truth=None,

        metadata={
            "experiment":
                "gsv-omitted-leverage-v1",
            "dataset_index": int(dataset_index),
            "generating_theta": truth.tolist(),
            "generating_leverage_rho":
                float(LEVERAGE_RHO),
            "fitted_model_leverage_rho": 0.0,
            "observed_seed": int(observed_seed),
            "design":
                "negative return--future-volatility "
                "dependence fitted by symmetric GSV",
        },
    )

    # ----------------------------------------------------------
    # Posterior summaries
    # ----------------------------------------------------------
    weights = result.weights / result.weights.sum()

    post_mean = np.sum(
        result.particles * weights[:, None],
        axis=0,
    )

    post_q05 = np.asarray([
        weighted_quantile(
            result.particles[:, j],
            0.05,
            weights,
        )
        for j in range(3)
    ])

    post_q95 = np.asarray([
        weighted_quantile(
            result.particles[:, j],
            0.95,
            weights,
        )
        for j in range(3)
    ])

    # ----------------------------------------------------------
    # Posterior predictive leverage + Level-2 surfaces
    # ----------------------------------------------------------
    ppc_rng = np.random.default_rng(
        stable_seed(
            20260811,
            "omitted-leverage-ppc",
            method,
            dataset_index,
        )
    )

    draw_idx = ppc_rng.choice(
        len(result.particles),
        size=int(args.ppc_draws),
        replace=True,
        p=weights,
    )

    theta_ppc = result.particles[draw_idx]

    obs_leverage = leverage_statistic(x_obs)

    grid, obs_sigma = ecf_surfaces(x_obs, cfg)

    ppc_leverage = np.empty(
        (int(args.ppc_draws), len(LEVERAGE_LAGS)),
        dtype=float,
    )

    ppc_sigma = np.empty(
        (
            int(args.ppc_draws),
            obs_sigma.shape[0],
            obs_sigma.shape[1],
            obs_sigma.shape[2],
        ),
        dtype=np.complex128,
    )

    for r, theta in enumerate(theta_ppc):
        xs = simulate_sv(
            theta=theta,
            T=T,
            rng=ppc_rng,
            burn_in=burn_in,
        )

        ppc_leverage[r] = leverage_statistic(xs)

        _, ppc_sigma[r] = ecf_surfaces(xs, cfg)

    mean_ppc_sigma = np.mean(ppc_sigma, axis=0)
    residual_sigma = obs_sigma - mean_ppc_sigma

    leverage_lo = np.quantile(
        ppc_leverage,
        0.05,
        axis=0,
    )

    leverage_hi = np.quantile(
        ppc_leverage,
        0.95,
        axis=0,
    )

    leverage_percentile = np.mean(
        ppc_leverage <= obs_leverage[None, :],
        axis=0,
    )

    # Save raw observed data too, so diagnostics never depend
    # on reconstructing the generator later.
    atomic_save_npz(
        out / "misspec_diagnostics.npz",

        observed_series=x_obs,
        generating_theta=truth,
        leverage_rho=np.asarray(LEVERAGE_RHO),

        posterior_mean=post_mean,
        posterior_q05=post_q05,
        posterior_q95=post_q95,

        theta_ppc=theta_ppc,

        leverage_lags=np.asarray(LEVERAGE_LAGS),
        observed_leverage=obs_leverage,
        ppc_leverage=ppc_leverage,
        ppc_leverage_q05=leverage_lo,
        ppc_leverage_q95=leverage_hi,
        ppc_leverage_percentile=
            leverage_percentile,

        ecf_grid=grid,
        ecf_lags=np.asarray(
            cfg["distance"]["lags"],
            dtype=int,
        ),
        observed_sigma=obs_sigma,
        ppc_sigma=ppc_sigma,
        mean_ppc_sigma=mean_ppc_sigma,
        residual_sigma=residual_sigma,
    )

    atomic_write_json(
        out / "misspec_summary.json",
        {
            "experiment":
                "gsv-omitted-leverage-v1",
            "method": method,
            "dataset_index": dataset_index,
            "T": T,
            "generating_theta": truth,
            "generating_rho": LEVERAGE_RHO,
            "fitted_rho": 0.0,

            "posterior_mean": post_mean,
            "posterior_q05": post_q05,
            "posterior_q95": post_q95,

            "posterior_displacement_from_generating_theta":
                post_mean - truth,

            "leverage_lags":
                list(LEVERAGE_LAGS),

            "observed_leverage":
                obs_leverage,

            "ppc_leverage_q05":
                leverage_lo,

            "ppc_leverage_q95":
                leverage_hi,

            "ppc_leverage_percentile":
                leverage_percentile,

            "ppc_draws": int(args.ppc_draws),

            "interpretation_note":
                "Generating theta is a reference value only. "
                "Because rho is omitted from the fitted model, "
                "posterior displacement is not conventional "
                "well-specified bias.",
        },
    )

    print_fit_summary(result)

    print("Misspecification diagnostics")
    print(f"  method: {method}")
    print(f"  dataset: {dataset_index}")
    print(f"  generating rho: {LEVERAGE_RHO}")

    for lag, obs, lo, hi, pct in zip(
        LEVERAGE_LAGS,
        obs_leverage,
        leverage_lo,
        leverage_hi,
        leverage_percentile,
    ):
        print(
            f"  leverage lag {lag}: "
            f"obs={obs:+.4f}, "
            f"PPC90=[{lo:+.4f},{hi:+.4f}], "
            f"percentile={pct:.3f}"
        )

    print("OMITTED_LEVERAGE_COMPLETE")


if __name__ == "__main__":
    main()
