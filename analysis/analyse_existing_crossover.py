#!/usr/bin/env python
"""Recreate the main Bilinear/GARCH crossover figures from combined_summary.csv.

This script does not replace the paired raw-NPZ analysis; it is a deterministic
summary-level visualisation that can be run locally without HPC.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Path to posterior_full_v3/combined_summary.csv")
    parser.add_argument("--output", default="results/analysis/existing_crossover")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    methods = list(df["discrepancy"].drop_duplicates())
    for model in df["model"].drop_duplicates():
        d = df[df.model == model]
        for metric, ylabel in (
            ("rmse_truth", "RMSE against truth"),
            ("mean_ci_width", "Mean 90% interval width"),
            ("coverage_truth", "Truth coverage"),
            ("bias_truth", "Bias against truth"),
        ):
            fig, ax = plt.subplots(figsize=(8.5, 5))
            for method in methods:
                m = d[d.discrepancy == method].sort_values("T")
                ax.plot(m["T"], m[metric], marker="o", label=method)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(d["T"].unique()), [str(v) for v in sorted(d["T"].unique())])
            if metric == "coverage_truth":
                ax.axhline(float(d["ci_level"].iloc[0]), linestyle="--", label="nominal")
            ax.set_xlabel("T")
            ax.set_ylabel(ylabel)
            ax.set_title(model)
            ax.legend(ncol=2, fontsize=8)
            fig.tight_layout()
            fig.savefig(out / f"{model}_{metric}.png", dpi=200)
            plt.close(fig)
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
