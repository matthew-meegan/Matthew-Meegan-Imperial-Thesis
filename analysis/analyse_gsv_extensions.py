#!/usr/bin/env python
"""Analyse GSV landscapes, simulated SMC stability, and scale ablation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from abcgsv.discrepancies import METHODS
from abcgsv.models import PARAMETER_NAMES
from abcgsv.utils import atomic_write_json, load_config, project_root


def analyse_landscapes(out: Path) -> pd.DataFrame:
    rows: list[dict] = []
    root = project_root() / "results" / "gsv_landscape"
    truth_map: dict[str, float] = {}
    for method in METHODS:
        for parameter in PARAMETER_NAMES:
            base = root / method / parameter
            meta = json.loads((base / "summary.json").read_text())
            with np.load(base / "landscape.npz", allow_pickle=False) as f:
                grid = f["grid"]
                mean = f["mean_distance"]
                se = f["se_distance"]
            truth_map[parameter] = float(meta["truth"])
            for g, m, s in zip(grid, mean, se):
                rows.append({
                    "method": method, "parameter": parameter,
                    "grid_value": float(g), "mean_distance": float(m),
                    "se_distance": float(s), "truth": float(meta["truth"]),
                    "argmin": float(meta["argmin"]),
                    "argmin_error": float(meta["argmin_error"]),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "landscape_long.csv", index=False)
    argmins = df.groupby(["method", "parameter"], as_index=False).first()[
        ["method", "parameter", "truth", "argmin", "argmin_error"]
    ]
    argmins.to_csv(out / "landscape_argmins.csv", index=False)
    for parameter in PARAMETER_NAMES:
        fig, ax = plt.subplots(figsize=(9, 5))
        d = df[df.parameter == parameter]
        for method in METHODS:
            m = d[d.method == method].sort_values("grid_value")
            ax.plot(m.grid_value, m.mean_distance, marker="o", markersize=3, label=method)
        ax.axvline(truth_map[parameter], linestyle="--", label="truth")
        ax.set_xlabel(parameter)
        ax.set_ylabel("Mean calibrated distance")
        ax.set_title(f"GSV one-at-a-time identification: {parameter}")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"landscape_{parameter}.png", dpi=200)
        plt.close(fig)
    return argmins


def analyse_stability(out: Path, cfg: dict) -> pd.DataFrame:
    rows: list[dict] = []
    n_seeds = len(cfg["stability"]["seeds"])
    root = project_root() / "results" / "gsv_stability"
    for method in METHODS:
        for s in range(n_seeds):
            payload = json.loads((root / method / f"seed_{s}" / "metadata.json").read_text())
            for parameter in PARAMETER_NAMES:
                p = payload["posterior_summary"][parameter]
                rows.append({
                    "method": method, "seed_index": s, "parameter": parameter,
                    "mean": p["mean"], "bias": p["bias"],
                    "ci_low": p["ci_low"], "ci_high": p["ci_high"],
                    "ci_width": p["ci_width"], "covers": int(p["covers_truth"]),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "stability_seed_level.csv", index=False)
    summary = df.groupby(["method", "parameter"], as_index=False).agg(
        mean_of_posterior_means=("mean", "mean"),
        between_seed_sd=("mean", "std"),
        mean_absolute_bias=("bias", lambda x: float(np.mean(np.abs(x)))),
        mean_interval_width=("ci_width", "mean"),
        coverage_across_seeds=("covers", "mean"),
    )
    summary.to_csv(out / "stability_summary.csv", index=False)
    for parameter in PARAMETER_NAMES:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        d = summary[summary.parameter == parameter].set_index("method").loc[list(METHODS)]
        x = np.arange(len(d))
        ax.bar(x, d["between_seed_sd"])
        ax.set_xticks(x, d.index, rotation=35, ha="right")
        ax.set_ylabel("SD of posterior mean across SMC seeds")
        ax.set_title(f"SMC algorithmic stability: {parameter}")
        fig.tight_layout()
        fig.savefig(out / f"stability_{parameter}.png", dpi=200)
        plt.close(fig)
    return summary


def analyse_ablation(out: Path, cfg: dict) -> pd.DataFrame:
    rows: list[dict] = []
    root = project_root() / "results" / "gsv_scale_ablation"
    for label, include_scale in (("without_scale", False), ("with_scale", True)):
        for method in METHODS:
            payload = json.loads((root / label / method / "metadata.json").read_text())
            for parameter in PARAMETER_NAMES:
                p = payload["posterior_summary"][parameter]
                rows.append({
                    "method": method, "include_scale": include_scale,
                    "parameter": parameter, "mean": p["mean"], "bias": p["bias"],
                    "absolute_error": p["absolute_error"], "ci_low": p["ci_low"],
                    "ci_high": p["ci_high"], "ci_width": p["ci_width"],
                    "covers": int(p["covers_truth"]),
                })
    df = pd.DataFrame(rows)
    pi_prior_90_width = 2.0 * norm.ppf(0.95) * float(cfg["prior"]["pi"]["sd"])
    df["pi_prior_90_width"] = pi_prior_90_width
    df.to_csv(out / "scale_ablation.csv", index=False)
    for parameter in PARAMETER_NAMES:
        fig, ax = plt.subplots(figsize=(10, 5))
        d = df[df.parameter == parameter]
        no = d[~d.include_scale].set_index("method").loc[list(METHODS)]
        yes = d[d.include_scale].set_index("method").loc[list(METHODS)]
        x = np.arange(len(METHODS)); width = 0.38
        ax.bar(x - width / 2, no.ci_width, width=width, label="Dependence only")
        ax.bar(x + width / 2, yes.ci_width, width=width, label="Dependence + common scale")
        if parameter == "pi":
            ax.axhline(pi_prior_90_width, linestyle="--", label="Prior 90% width")
        ax.set_xticks(x, METHODS, rotation=35, ha="right")
        ax.set_ylabel("90% posterior interval width")
        ax.set_title(f"Scale-channel ablation: {parameter}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"scale_ablation_{parameter}.png", dpi=200)
        plt.close(fig)
    return df


def main() -> None:
    cfg = load_config()
    out = project_root() / "results" / "analysis" / "gsv_extensions"
    out.mkdir(parents=True, exist_ok=True)
    argmins = analyse_landscapes(out)
    stability = analyse_stability(out, cfg)
    ablation = analyse_ablation(out, cfg)
    atomic_write_json(out / "completion.json", {
        "complete": True,
        "landscape_combinations": int(len(argmins)),
        "stability_summary_rows": int(len(stability)),
        "ablation_rows": int(len(ablation)),
    })
    print("Landscape argmins")
    print(argmins.to_string(index=False))
    print("\nStability")
    print(stability.to_string(index=False))


if __name__ == "__main__":
    main()
