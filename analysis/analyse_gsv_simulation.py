#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

from abcgsv.discrepancies import METHODS
from abcgsv.models import PARAMETER_NAMES
from abcgsv.utils import atomic_write_json, load_config, project_root, stable_seed


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    z = norm.ppf(0.5 + level / 2)
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def bootstrap_mean_ci(values: np.ndarray, seed: int, B: int = 10000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(B)
    for start in range(0, B, 1000):
        b = min(1000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        means[start:start + b] = values[idx].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(ordered):
        val = min(1.0, (m - rank) * pvalues[key])
        running = max(running, val)
        adjusted[key] = running
    return adjusted


def load_rows() -> pd.DataFrame:
    rows = []
    root = project_root() / "results" / "gsv_sim"
    for method in METHODS:
        for path in sorted((root / method).glob("dataset_*/metadata.json")):
            payload = json.loads(path.read_text())
            d = int(payload["dataset_index"])
            smc = payload["posterior_summary"]["smc"]
            for param in PARAMETER_NAMES:
                s = payload["posterior_summary"][param]
                rows.append({
                    "method": method,
                    "dataset": d,
                    "parameter": param,
                    "mean": s["mean"],
                    "bias": s["bias"],
                    "squared_error": s["squared_error"],
                    "absolute_error": s["absolute_error"],
                    "ci_width": s["ci_width"],
                    "covers": int(s["covers_truth"]),
                    "final_epsilon": smc["final_epsilon"],
                    "final_acceptance_rate": smc["final_acceptance_rate"],
                    "final_ess": smc["final_ess"],
                    "total_simulations": smc["total_simulations"],
                    "elapsed_seconds": smc["elapsed_seconds"],
                })
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    expected = len(METHODS) * int(cfg["simulation_study"]["datasets"]) * len(PARAMETER_NAMES)
    df = load_rows()
    if len(df) != expected:
        raise RuntimeError(f"Expected {expected} parameter rows, found {len(df)}")
    out = project_root() / "results" / "analysis" / "gsv_sim"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dataset_level.csv", index=False)

    summary_rows = []
    for (method, param), g in df.groupby(["method", "parameter"], sort=False):
        rmse = float(np.sqrt(g["squared_error"].mean()))
        coverage = float(g["covers"].mean())
        cov_lo, cov_hi = wilson_interval(int(g["covers"].sum()), len(g))
        bias_lo, bias_hi = bootstrap_mean_ci(g["bias"].to_numpy(), stable_seed(method, param, "bias"))
        mse_lo, mse_hi = bootstrap_mean_ci(g["squared_error"].to_numpy(), stable_seed(method, param, "mse"))
        summary_rows.append({
            "method": method,
            "parameter": param,
            "bias": float(g["bias"].mean()),
            "bias_ci_low": bias_lo,
            "bias_ci_high": bias_hi,
            "rmse": rmse,
            "rmse_ci_low": float(np.sqrt(max(mse_lo, 0.0))),
            "rmse_ci_high": float(np.sqrt(max(mse_hi, 0.0))),
            "mae": float(g["absolute_error"].mean()),
            "mean_ci_width": float(g["ci_width"].mean()),
            "coverage": coverage,
            "coverage_ci_low": cov_lo,
            "coverage_ci_high": cov_hi,
            "mean_total_simulations": float(g["total_simulations"].mean()),
            "mean_elapsed_seconds": float(g["elapsed_seconds"].mean()),
            "mean_final_ess": float(g["final_ess"].mean()),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary.csv", index=False)

    pairwise_rows = []
    pvals: dict[str, float] = {}
    for param in PARAMETER_NAMES:
        ref = df[(df.method == "L2") & (df.parameter == param)].set_index("dataset")
        for method in METHODS:
            if method == "L2":
                continue
            cur = df[(df.method == method) & (df.parameter == param)].set_index("dataset")
            common = ref.index.intersection(cur.index)
            diff = cur.loc[common, "squared_error"].to_numpy() - ref.loc[common, "squared_error"].to_numpy()
            ci = bootstrap_mean_ci(diff, stable_seed(param, method, "paired"))
            try:
                p = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
            except ValueError:
                p = 1.0
            key = f"{param}|{method}"
            pvals[key] = p
            pairwise_rows.append({
                "parameter": param,
                "method_minus_L2": method,
                "mean_mse_difference": float(np.mean(diff)),
                "ci_low": ci[0],
                "ci_high": ci[1],
                "L2_better_fraction": float(np.mean(diff > 0)),
                "wilcoxon_p": p,
            })
    adjusted = holm_adjust(pvals)
    for row in pairwise_rows:
        row["holm_p"] = adjusted[f"{row['parameter']}|{row['method_minus_L2']}"]
    pd.DataFrame(pairwise_rows).to_csv(out / "paired_vs_L2.csv", index=False)

    for metric, ylabel in (("rmse", "RMSE"), ("mean_ci_width", "Mean 90% interval width")):
        for param in PARAMETER_NAMES:
            plot_df = summary[summary.parameter == param].set_index("method").loc[list(METHODS)]
            fig, ax = plt.subplots(figsize=(9, 4.8))
            x = np.arange(len(plot_df))
            ax.bar(x, plot_df[metric].to_numpy())
            ax.set_xticks(x, plot_df.index, rotation=35, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(f"GSV simulation: {param}")
            fig.tight_layout()
            fig.savefig(out / f"{metric}_{param}.png", dpi=200)
            plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, param in zip(axes, PARAMETER_NAMES):
        p = summary[summary.parameter == param].set_index("method").loc[list(METHODS)]
        x = np.arange(len(p))
        lower_err = (p.coverage - p.coverage_ci_low).to_numpy(dtype=float)
        upper_err = (p.coverage_ci_high - p.coverage).to_numpy(dtype=float)
        if np.any(lower_err < -1e-12) or np.any(upper_err < -1e-12):
            raise ValueError("Coverage point estimate lies outside its reported interval.")
        yerr = np.vstack([
            np.maximum(lower_err, 0.0),
            np.maximum(upper_err, 0.0),
        ])
        ax.errorbar(x, p.coverage, yerr=yerr, fmt="o", capsize=3)
        ax.axhline(float(cfg["simulation_study"]["ci_level"]), linestyle="--")
        ax.set_xticks(x, p.index, rotation=45, ha="right")
        ax.set_title(param)
    axes[0].set_ylabel("Coverage with Wilson 95% interval")
    fig.tight_layout()
    fig.savefig(out / "coverage.png", dpi=200)
    plt.close(fig)

    atomic_write_json(out / "completion.json", {
        "complete": True,
        "dataset_rows": int(len(df)),
        "summary_rows": int(len(summary)),
    })
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
