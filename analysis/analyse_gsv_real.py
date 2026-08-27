#!/usr/bin/env python
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from abcgsv.discrepancies import METHODS
from abcgsv.models import PARAMETER_NAMES
from abcgsv.smc_abc import load_smc_result
from abcgsv.utils import atomic_write_json, load_config, project_root, weighted_quantile


def main() -> None:
    cfg = load_config()
    n_seeds = len(cfg["real_data"]["seeds"])
    canonical_seed = int(cfg["predictive"]["real_seed_index"])
    if not 0 <= canonical_seed < n_seeds:
        raise ValueError("predictive.real_seed_index is outside configured real-data seeds")
    out = project_root() / "results" / "analysis" / "gsv_real"
    out.mkdir(parents=True, exist_ok=True)
    seed_rows: list[dict] = []
    canonical_rows: list[dict] = []
    pooled_sensitivity_rows: list[dict] = []

    for method in METHODS:
        all_particles: list[np.ndarray] = []
        all_weights: list[np.ndarray] = []
        for s in range(n_seeds):
            base = project_root() / "results" / "gsv_real" / method / f"seed_{s}"
            result = load_smc_result(base / "smc_result.npz")
            if not result.complete:
                raise RuntimeError(f"Incomplete real-data fit: {base}")
            meta = json.loads((base / "metadata.json").read_text())
            smc = meta["posterior_summary"]["smc"]
            for name in PARAMETER_NAMES:
                ps = meta["posterior_summary"][name]
                seed_rows.append({
                    "method": method, "seed_index": s, "parameter": name,
                    "mean": ps["mean"], "median": ps["median"],
                    "ci_low": ps["ci_low"], "ci_high": ps["ci_high"],
                    "ci_width": ps["ci_width"],
                    "final_epsilon": smc["final_epsilon"],
                    "final_acceptance_rate": smc["final_acceptance_rate"],
                    "final_ess": smc["final_ess"],
                    "total_simulations": smc["total_simulations"],
                    "elapsed_seconds": smc["elapsed_seconds"],
                })
            if s == canonical_seed:
                for j, name in enumerate(PARAMETER_NAMES):
                    q = weighted_quantile(result.particles[:, j], [0.05, 0.5, 0.95], result.weights)
                    canonical_rows.append({
                        "method": method, "seed_index": s, "parameter": name,
                        "mean": float(np.sum(result.weights * result.particles[:, j])),
                        "q05": float(q[0]), "median": float(q[1]), "q95": float(q[2]),
                    })
            all_particles.append(result.particles)
            all_weights.append(result.weights / n_seeds)

        # Descriptive only: useful for checking whether pooling changes the answer,
        # but not used for formal predictive scoring because final epsilons differ.
        p = np.vstack(all_particles)
        w = np.concatenate(all_weights); w /= w.sum()
        for j, name in enumerate(PARAMETER_NAMES):
            q = weighted_quantile(p[:, j], [0.05, 0.5, 0.95], w)
            pooled_sensitivity_rows.append({
                "method": method, "parameter": name,
                "mean": float(np.sum(w * p[:, j])),
                "q05": float(q[0]), "median": float(q[1]), "q95": float(q[2]),
                "interpretation": "descriptive equal mixture of adaptive SMC replicate runs",
            })

    seed_df = pd.DataFrame(seed_rows)
    canonical_df = pd.DataFrame(canonical_rows)
    pooled_df = pd.DataFrame(pooled_sensitivity_rows)
    seed_df.to_csv(out / "seed_level_posteriors.csv", index=False)
    canonical_df.to_csv(out / "canonical_posteriors.csv", index=False)
    pooled_df.to_csv(out / "pooled_sensitivity_posteriors.csv", index=False)

    stability = seed_df.groupby(["method", "parameter"], as_index=False).agg(
        between_seed_sd_of_mean=("mean", "std"),
        epsilon_mean=("final_epsilon", "mean"),
        epsilon_sd=("final_epsilon", "std"),
        acceptance_mean=("final_acceptance_rate", "mean"),
        simulations_mean=("total_simulations", "mean"),
        runtime_mean_seconds=("elapsed_seconds", "mean"),
    )
    stability["epsilon_cv"] = stability["epsilon_sd"] / stability["epsilon_mean"].abs().clip(lower=1e-12)
    stability.to_csv(out / "smc_seed_stability.csv", index=False)

    predictive_rows = []
    for method in METHODS:
        path = project_root() / "results" / "gsv_predictive" / method / "predictive_summary.json"
        payload = json.loads(path.read_text())
        predictive_rows.append({
            "method": method,
            "canonical_real_seed_index": payload["canonical_real_seed_index"],
            "total_log_score": payload["total_log_score"],
            "mean_log_score": payload["mean_log_score"],
            "variance_forecast_rmse": payload["variance_forecast_rmse_against_squared_return"],
            "ppc_features_inside_90pct": int(sum(v["inside_90pct"] for v in payload["ppc"].values())),
            "ppc_features_total": len(payload["ppc"]),
        })
    pred_df = pd.DataFrame(predictive_rows).sort_values("total_log_score", ascending=False)
    pred_df.to_csv(out / "predictive_comparison.csv", index=False)

    benchmark_path = project_root() / "results" / "analysis" / "pmmh" / "summary.csv"
    benchmark = pd.read_csv(benchmark_path) if benchmark_path.exists() else None
    for param in PARAMETER_NAMES:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        d = canonical_df[canonical_df.parameter == param].set_index("method").loc[list(METHODS)]
        x = np.arange(len(d))
        y = d["median"].to_numpy()
        yerr = np.vstack([y - d["q05"].to_numpy(), d["q95"].to_numpy() - y])
        ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=4, label=f"ABC seed {canonical_seed}")
        if benchmark is not None:
            b = benchmark[benchmark.parameter == param].iloc[0]
            ax.axhspan(b.q05, b.q95, alpha=0.15, label="PMMH 90% interval")
            ax.axhline(b["mean"], linestyle="--", label="PMMH mean")
        ax.legend()
        ax.set_xticks(x, d.index, rotation=35, ha="right")
        ax.set_ylabel(param)
        ax.set_title(f"Real S&P 500 GSV posterior: {param}")
        fig.tight_layout()
        fig.savefig(out / f"posterior_{param}.png", dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    d = pred_df.set_index("method").loc[list(METHODS)]
    ax.bar(np.arange(len(d)), d["mean_log_score"])
    ax.set_xticks(np.arange(len(d)), d.index, rotation=35, ha="right")
    ax.set_ylabel("Mean held-out log predictive score")
    ax.set_title("S&P 500 holdout comparison (higher is better)")
    fig.tight_layout()
    fig.savefig(out / "heldout_logscore.png", dpi=200)
    plt.close(fig)

    atomic_write_json(out / "completion.json", {
        "complete": True,
        "canonical_real_seed_index": canonical_seed,
        "seed_rows": int(len(seed_df)),
    })
    print("Canonical ABC posteriors")
    print(canonical_df.to_string(index=False))
    print("\nSMC seed stability")
    print(stability.to_string(index=False))
    print("\nPredictive comparison")
    print(pred_df.to_string(index=False))


if __name__ == "__main__":
    main()
