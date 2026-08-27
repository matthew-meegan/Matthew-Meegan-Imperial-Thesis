"""
discrepancy_registry.py
=======================
One uniform interface over every discrepancy so the comparison is byte-identical
across methods (same prepare/distance contract, same standardisation, matched lag
horizon). This is the anti-cherry-picking harness: an experiment loop never
special-cases a method, so no method can be advantaged by incidental differences
in how it is called.

Each entry is a dict:
    label   : human-readable name (used in filenames/tables)
    family  : "spectral" | "time-domain" | "ABC-native"
    prepare : x_obs -> prep         (precompute observed once)
    distance: (prep, x_sim) -> float

All methods share: standardise=True, lags (1..5) where applicable, and for the
Wasserstein delay reconstruction an embedding order k=3 (its analogue of the lag
truncation; report a small sensitivity over k).

Requires discrepancies.py on the path. scipy only if the exact-Wasserstein entry
is used.
"""
from __future__ import annotations
import numpy as np

from discrepancies import (
    log_periodogram_distance,
    transformed_spectral_distance,
    ecf_prepare_observed, ecf_distance_to_prepared,
    ecf_energy_prepare_observed, ecf_energy_distance_to_prepared,
    auto_dcov_prepare_observed, auto_dcov_distance_to_prepared,
    wasserstein_prepare_observed, wasserstein_distance_to_prepared,
)

LAGS = (1, 2, 3, 4, 5)
WASS_K = 3
WASS_NPROJ = 64
WASS_SEED = 12345


def _sq(z):
    z = np.asarray(z, float); return z * z


def _abs(z):
    return np.abs(np.asarray(z, float))


# --- L0 / L1 have no native prepared form; wrap to the same contract ---------
def _prep_raw(x_obs):
    return {"x_obs": np.asarray(x_obs, float)}


def build_registry(include_exact_wasserstein=False, include_l2_energy=True):
    """Return an ordered dict {key: entry}. Keys are filename-safe."""
    reg = {
        "L0": dict(
            label="Level 0 (log-periodogram)", family="spectral",
            prepare=_prep_raw,
            distance=lambda p, xs: log_periodogram_distance(p["x_obs"], xs),
        ),
        "L1-sq": dict(
            label="Level 1 (X^2)", family="spectral",
            prepare=_prep_raw,
            distance=lambda p, xs: transformed_spectral_distance(p["x_obs"], xs, _sq),
        ),
        "L1-abs": dict(
            label="Level 1 (|X|)", family="spectral",
            prepare=_prep_raw,
            distance=lambda p, xs: transformed_spectral_distance(p["x_obs"], xs, _abs),
        ),
        "L2": dict(
            label="Level 2 (ECF sigma_j)", family="spectral",
            prepare=lambda xo: ecf_prepare_observed(xo, lags=LAGS),
            distance=ecf_distance_to_prepared,
        ),
        "L2-energy": dict(
            label="L2-energy (surface->scalar ablation)", family="diagnostic",
            prepare=lambda xo: ecf_energy_prepare_observed(xo, lags=LAGS),
            distance=ecf_energy_distance_to_prepared,
        ),
        "auto-dcov": dict(
            label="auto distance covariance", family="time-domain",
            prepare=lambda xo: auto_dcov_prepare_observed(xo, lags=LAGS),
            distance=auto_dcov_distance_to_prepared,
        ),
        "wass-sliced": dict(
            label=f"Wasserstein delay (k={WASS_K}, sliced)", family="ABC-native",
            prepare=lambda xo: wasserstein_prepare_observed(
                xo, k=WASS_K, solver="sliced", n_proj=WASS_NPROJ, proj_seed=WASS_SEED),
            distance=wasserstein_distance_to_prepared,
        ),
    }
    if not include_l2_energy:
        reg.pop("L2-energy", None)
    if include_exact_wasserstein:
        reg["wass-exact"] = dict(
            label=f"Wasserstein delay (k={WASS_K}, exact)", family="ABC-native",
            prepare=lambda xo: wasserstein_prepare_observed(xo, k=WASS_K, solver="exact"),
            distance=wasserstein_distance_to_prepared,
        )
    return reg


def rejection_abc_all(x_obs, simulate, draw_prior, rng,
                      n_abc=2000, accept_frac=0.05, registry=None,
                      include_exact_wasserstein=False):
    """
    Rejection ABC for ONE observed dataset across ALL discrepancies, using COMMON
    RANDOM NUMBERS (the same simulated draws scored by every discrepancy) so the
    only thing that differs between methods is the discrepancy itself.

    simulate(theta, rng) -> series ;  draw_prior(rng) -> theta.
    Returns {key: {"theta": accepted thetas, "dist": all distances, "idx": kept idx}}.
    """
    reg = registry or build_registry(include_exact_wasserstein)
    preps = {k: e["prepare"](x_obs) for k, e in reg.items()}
    n_keep = max(1, int(n_abc * accept_frac))

    theta = np.empty(n_abc)
    dists = {k: np.empty(n_abc) for k in reg}
    for i in range(n_abc):
        th = draw_prior(rng)
        xs = simulate(th, rng)             # common random numbers across discrepancies
        theta[i] = th
        for k, e in reg.items():
            dists[k][i] = e["distance"](preps[k], xs)

    out = {}
    for k in reg:
        d = dists[k]
        idx = np.argpartition(d, n_keep - 1)[:n_keep]
        out[k] = {"theta": theta[idx], "dist": d, "idx": idx,
                  "label": reg[k]["label"]}
    return out


if __name__ == "__main__":
    # Tiny smoke run: bilinear, one dataset, all discrepancies, then auto-save.
    import math
    from results_io import ResultSaver

    def simulate_bilinear(b, rng, T=500, burn=300):
        n = T + burn; e = rng.normal(size=n); x = np.zeros(n)
        for t in range(2, n):
            x[t] = e[t] + b * x[t - 2] * e[t - 1]
            if not np.isfinite(x[t]) or abs(x[t]) > 1e8:
                x[t] = 0.0
        return x[burn:]

    rng = np.random.default_rng(0)
    x_obs = simulate_bilinear(0.5, rng)
    res = rejection_abc_all(
        x_obs,
        simulate=lambda th, r: simulate_bilinear(th, r),
        draw_prior=lambda r: r.uniform(0.0, 0.9),
        rng=rng, n_abc=300, accept_frac=0.1,
        include_exact_wasserstein=True,
    )
    for k, v in res.items():
        print(f"{k:12s} {v['label']:34s} post-mean b = {v['theta'].mean():.3f}")

    saver = ResultSaver("smoke-abc", result_dir="/tmp/reg_demo",
                        base_meta={"seed": 0, "n_abc": 300})
    saver.save(res, model="BILINEAR",
               params={"b": 0.5, "T": 500, "n_abc": 300, "accept": 0.1})
    print("smoke run saved.")