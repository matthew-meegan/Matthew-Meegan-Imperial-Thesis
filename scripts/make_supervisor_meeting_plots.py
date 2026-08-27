#!/usr/bin/env python3
"""Create concise supervisor-meeting figures from the current GSV HPC outputs.

Run this from the root of the ``abc_gsv_hpc`` project:

    python scripts/make_supervisor_meeting_plots.py

By default the script uses the seven completed sentinel fits:

    results/gsv_sim/<method>/dataset_000/metadata.json
    results/gsv_real/<method>/seed_0/metadata.json

After the deeper checks finish, use:

    python scripts/make_supervisor_meeting_plots.py --source deep

Outputs are written to ``meeting_outputs/`` as PNG, PDF and CSV files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = [
    "L0",
    "L1-sq",
    "L1-abs",
    "L2",
    "L2-energy",
    "auto-dcov",
    "wass-sliced",
]

METHOD_LABELS = {
    "L0": "L0",
    "L1-sq": "L1 squared",
    "L1-abs": "L1 absolute",
    "L2": "Full L2",
    "L2-energy": "L2 energy",
    "auto-dcov": "Auto-dCov",
    "wass-sliced": "Wasserstein",
}

PARAMETERS = ["pi", "phi", "sigma_eta"]
PARAMETER_LABELS = {
    "pi": r"$\pi$ (volatility level)",
    "phi": r"$\phi$ (persistence)",
    "sigma_eta": r"$\sigma_\eta$ (volatility innovation)",
}

TRUTH = {
    "pi": 0.1850340371976182,
    "phi": 0.9,
    "sigma_eta": 0.363,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Root directory of abc_gsv_hpc (default: current directory).",
    )
    parser.add_argument(
        "--source",
        choices=("sentinel", "deep", "auto"),
        default="sentinel",
        help=(
            "Use current sentinel fits, deeper fits, or automatically prefer "
            "deeper fits when all 14 are available."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <root>/meeting_outputs).",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing expected result file: {path}")
    return json.loads(path.read_text())


def all_deep_results_exist(root: Path) -> bool:
    paths = []
    for branch in ("simulation", "real"):
        for method in METHODS:
            paths.append(root / "results" / "gsv_deep" / branch / method / "metadata.json")
    return all(path.exists() for path in paths)


def metadata_path(root: Path, branch: str, method: str, source: str) -> Path:
    if source == "deep":
        return root / "results" / "gsv_deep" / branch / method / "metadata.json"

    if branch == "simulation":
        return root / "results" / "gsv_sim" / method / "dataset_000" / "metadata.json"

    return root / "results" / "gsv_real" / method / "seed_0" / "metadata.json"


def load_posterior_rows(root: Path, source: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for branch in ("simulation", "real"):
        for method in METHODS:
            path = metadata_path(root, branch, method, source)
            payload = read_json(path)
            posterior = payload["posterior_summary"]
            smc = posterior["smc"]

            for parameter in PARAMETERS:
                summary = posterior[parameter]
                rows.append(
                    {
                        "branch": branch,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "parameter": parameter,
                        "mean": float(summary["mean"]),
                        "ci_low": float(summary["ci_low"]),
                        "ci_high": float(summary["ci_high"]),
                        "ci_width": float(summary["ci_width"]),
                        "truth": TRUTH[parameter] if branch == "simulation" else np.nan,
                        "populations": int(smc["populations"]),
                        "final_epsilon": float(smc["final_epsilon"]),
                        "final_acceptance_rate": float(smc["final_acceptance_rate"]),
                        "final_ess": float(smc["final_ess"]),
                        "total_simulations": int(smc["total_simulations"]),
                        "elapsed_minutes": float(smc["elapsed_seconds"]) / 60.0,
                        "metadata_file": str(path),
                    }
                )

    return pd.DataFrame(rows)


def plot_posterior_summary(df: pd.DataFrame, out_dir: Path, source: str) -> None:
    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(14.5, 8.2),
        constrained_layout=True,
    )

    branches = [
        ("simulation", "Simulated GSV: parameter recovery"),
        ("real", "S&P 500: posterior inference"),
    ]

    y = np.arange(len(METHODS))

    for row_index, (branch, row_title) in enumerate(branches):
        for column_index, parameter in enumerate(PARAMETERS):
            ax = axes[row_index, column_index]
            subset = (
                df[(df["branch"] == branch) & (df["parameter"] == parameter)]
                .set_index("method")
                .loc[METHODS]
            )

            means = subset["mean"].to_numpy()
            lower = means - subset["ci_low"].to_numpy()
            upper = subset["ci_high"].to_numpy() - means

            ax.errorbar(
                means,
                y,
                xerr=np.vstack([lower, upper]),
                fmt="o",
                capsize=3,
                linewidth=1.2,
            )

            if branch == "simulation":
                ax.axvline(TRUTH[parameter], linestyle="--", linewidth=1.2)

            ax.set_yticks(y)
            if column_index == 0:
                ax.set_yticklabels([METHOD_LABELS[m] for m in METHODS])
                ax.set_ylabel(row_title)
            else:
                ax.set_yticklabels([])

            ax.invert_yaxis()
            ax.set_xlabel(PARAMETER_LABELS[parameter])
            ax.grid(axis="x", alpha=0.25)

            if row_index == 0:
                ax.set_title(PARAMETER_LABELS[parameter])

    fig.suptitle(
        "GSV extension: 90% SMC-ABC posterior intervals across discrepancies\n"
        f"Result source: {source}",
        fontsize=15,
    )

    for extension in ("png", "pdf"):
        fig.savefig(
            out_dir / f"gsv_hpc_posterior_summary_{source}.{extension}",
            dpi=250 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def load_landscape_rows(root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    landscape_root = root / "results" / "gsv_landscape"

    for path in landscape_root.glob("*/*/summary.json"):
        payload = read_json(path)
        rows.append(
            {
                "method": payload["method"],
                "method_label": METHOD_LABELS[payload["method"]],
                "parameter": payload["parameter"],
                "truth": float(payload["truth"]),
                "argmin": float(payload["argmin"]),
                "argmin_error": float(payload["argmin_error"]),
            }
        )

    expected = len(METHODS) * len(PARAMETERS)
    if len(rows) != expected:
        print(
            f"Landscape plot skipped: expected {expected} summaries but found {len(rows)}."
        )
        return pd.DataFrame()

    return pd.DataFrame(rows)


def plot_landscapes(df: pd.DataFrame, out_dir: Path) -> None:
    if df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)
    y = np.arange(len(METHODS))

    for ax, parameter in zip(axes, PARAMETERS):
        subset = df[df["parameter"] == parameter].set_index("method").loc[METHODS]
        ax.scatter(subset["argmin"], y)
        ax.axvline(TRUTH[parameter], linestyle="--", linewidth=1.2)
        ax.set_yticks(y)
        if parameter == "pi":
            ax.set_yticklabels([METHOD_LABELS[m] for m in METHODS])
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_xlabel(PARAMETER_LABELS[parameter])
        ax.set_title(PARAMETER_LABELS[parameter])
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "One-at-a-time identification check: distance-minimising value versus truth",
        fontsize=14,
    )

    for extension in ("png", "pdf"):
        fig.savefig(
            out_dir / f"gsv_identification_landscapes.{extension}",
            dpi=250 if extension == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def write_meeting_table(df: pd.DataFrame, out_dir: Path) -> None:
    columns = [
        "branch",
        "method",
        "parameter",
        "mean",
        "ci_low",
        "ci_high",
        "ci_width",
        "truth",
        "populations",
        "final_acceptance_rate",
        "final_ess",
        "total_simulations",
        "elapsed_minutes",
    ]
    df[columns].to_csv(out_dir / "gsv_hpc_meeting_table.csv", index=False)


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    out_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else root / "meeting_outputs"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    if source == "auto":
        source = "deep" if all_deep_results_exist(root) else "sentinel"

    posterior_df = load_posterior_rows(root, source)
    write_meeting_table(posterior_df, out_dir)
    plot_posterior_summary(posterior_df, out_dir, source)

    landscape_df = load_landscape_rows(root)
    if not landscape_df.empty:
        landscape_df.to_csv(out_dir / "gsv_identification_landscapes.csv", index=False)
        plot_landscapes(landscape_df, out_dir)

    print(f"Created meeting outputs in: {out_dir}")
    print(f"Main figure: gsv_hpc_posterior_summary_{source}.png")
    if not landscape_df.empty:
        print("Diagnostic figure: gsv_identification_landscapes.png")
    print("Table: gsv_hpc_meeting_table.csv")


if __name__ == "__main__":
    main()
