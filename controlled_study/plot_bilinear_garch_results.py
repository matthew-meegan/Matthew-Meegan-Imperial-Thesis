#!/usr/bin/env python3
"""
Plot the Bilinear/GARCH posterior-study summary.

Usage:
    python plot_bilinear_garch_results.py combined_summary.csv

Outputs:
    posterior_study_summary.png
    posterior_study_summary.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DISCREPANCY_ORDER = [
    "L0",
    "L1-sq",
    "L1-abs",
    "L2",
    "L2-energy",
    "auto-dcov",
    "wass-sliced",
]

DISPLAY_NAMES = {
    "L0": "L0",
    "L1-sq": "L1-sq",
    "L1-abs": "L1-abs",
    "L2": "L2",
    "L2-energy": "L2-energy",
    "auto-dcov": "auto-dCov",
    "wass-sliced": "Wasserstein",
}

MARKERS = ["o", "s", "^", "D", "P", "X", "v"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file", type=Path, help="Path to combined_summary.csv")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("posterior_study_plots"),
        help="Directory for output figures",
    )
    args = parser.parse_args()

    if not args.csv_file.exists():
        raise FileNotFoundError(f"Could not find: {args.csv_file}")

    df = pd.read_csv(args.csv_file)

    required = {
        "model",
        "T",
        "discrepancy",
        "rmse_truth",
        "mean_ci_width",
        "coverage_truth",
        "oracle_rmse_truth",
        "ci_level",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    models = ["BILINEAR", "GARCH"]
    metrics = [
        ("rmse_truth", "Parameter RMSE"),
        ("mean_ci_width", "Mean 90% interval width"),
        ("coverage_truth", "90% coverage"),
    ]

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(13, 12),
        sharex="col",
        constrained_layout=True,
    )

    for col, model in enumerate(models):
        model_df = df[df["model"] == model].copy()

        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]

            for marker, discrepancy in zip(MARKERS, DISCREPANCY_ORDER):
                part = (
                    model_df[model_df["discrepancy"] == discrepancy]
                    .sort_values("T")
                )
                if part.empty:
                    continue

                ax.plot(
                    part["T"],
                    part[metric],
                    marker=marker,
                    linewidth=1.8,
                    markersize=5,
                    label=DISPLAY_NAMES[discrepancy],
                )

            if metric == "rmse_truth":
                oracle = (
                    model_df[["T", "oracle_rmse_truth"]]
                    .drop_duplicates()
                    .sort_values("T")
                )
                ax.plot(
                    oracle["T"],
                    oracle["oracle_rmse_truth"],
                    linestyle="--",
                    linewidth=2,
                    label="Oracle",
                )

            if metric == "coverage_truth":
                nominal = float(model_df["ci_level"].iloc[0])
                ax.axhline(
                    nominal,
                    linestyle="--",
                    linewidth=1.5,
                    label="Nominal coverage",
                )
                ax.set_ylim(0, 1.03)

            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(model_df["T"].unique()))
            ax.set_xticklabels([str(x) for x in sorted(model_df["T"].unique())])
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)

            if row == 0:
                title = "Bilinear model" if model == "BILINEAR" else "GARCH model"
                ax.set_title(title, fontsize=13, fontweight="bold")

            if row == 2:
                ax.set_xlabel("Time-series length T")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Add any labels that only appear in other panels.
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.suptitle(
        "Repeated ABC posterior comparison across sample size",
        fontsize=15,
        fontweight="bold",
    )

    png_path = args.outdir / "posterior_study_summary.png"
    pdf_path = args.outdir / "posterior_study_summary.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
