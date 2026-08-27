#!/usr/bin/env python3
"""
make_thesis_plot_options.py
---------------------------
Builds a *gallery* of genuinely different figure options for the thesis,
using the results already produced locally/HPC.

Main design idea:
- do not just restyle the same chart 8 times;
- instead create different *views* of the same evidence,
  so the author can choose what best supports the narrative.

The script searches relative to its own location, so the easiest workflow is:
    1. run this file from the repository checkout,
    2. run it,
    3. inspect thesis_plot_options_gallery/ .

Outputs are saved as BOTH PDF and PNG.
Use PDF in Overleaf for line plots / vector graphics.
PNG is just for quick browsing.
"""
from __future__ import annotations

import json
import math
import tarfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import seaborn as sns

# -----------------------------------------------------------------------------
# Global style
# -----------------------------------------------------------------------------

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.15,
    rc={
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelweight": "regular",
        "grid.color": "#D9DDE3",
        "grid.linestyle": "-",
        "grid.alpha": 0.55,
        "axes.edgecolor": "#2F3640",
        "axes.linewidth": 0.8,
        "legend.frameon": True,
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#CFD6DE",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    },
)

# Palette kept close to what you already liked.
METHOD_ORDER = ["L0", "L1-sq", "L1-abs", "L2", "L2-energy", "auto-dcov", "wass-sliced"]
METHOD_LABELS = {
    "L0": "L0",
    "L1-sq": "L1-squared",
    "L1-abs": "L1-absolute",
    "L2": "Full Level 2",
    "L2-energy": "Integrated ECF profile",
    "auto-dcov": "auto-dCov",
    "wass-sliced": "Wasserstein",
}
METHOD_COLOURS = {
    "L0": "#1f77b4",
    "L1-sq": "#e66101",
    "L1-abs": "#cc79a7",
    "L2": "#009e73",
    "L2-energy": "#56b4e9",
    "auto-dcov": "#d99b00",
    "wass-sliced": "#4d4d4d",
}
METHOD_MARKERS = {
    "L0": "o",
    "L1-sq": "s",
    "L1-abs": "D",
    "L2": "^",
    "L2-energy": "v",
    "auto-dcov": "X",
    "wass-sliced": "P",
}

CONTROLLED_MODELS = {
    "AR1": {
        "title": "AR(1) control",
        "parameter": r"$\phi$",
        "truth": 0.50,
        "short": "AR(1)",
    },
    "BILINEAR": {
        "title": "Bilinear (white, nonlinear)",
        "parameter": r"$b$",
        "truth": 0.50,
        "short": "Bilinear",
    },
    "GARCH": {
        "title": "GARCH (symmetric)",
        "parameter": r"$\alpha$",
        "truth": 0.08,
        "short": "GARCH",
    },
    "GJR": {
        "title": "GJR-GARCH (leverage)",
        "parameter": r"$\gamma$",
        "truth": 0.12,
        "short": "GJR-GARCH",
    },
}

GSV_PARAMETERS = ["pi", "phi", "sigma_eta"]
GSV_PARAMETER_LABELS = {
    "pi": r"$\pi$",
    "phi": r"$\phi$",
    "sigma_eta": r"$\sigma_\eta$",
}
GSV_PARAMETER_TITLES = {
    "pi": r"$\pi$ (volatility level)",
    "phi": r"$\phi$ (persistence)",
    "sigma_eta": r"$\sigma_\eta$ (volatility innovation)",
}
# Data-generating values for SIMULATED GSV experiments only.
# Never draw these as reference lines on empirical S&P 500 figures.
GSV_TRUTH = {"pi": 0.1850340372, "phi": 0.9, "sigma_eta": 0.363}

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title, fontsize=11.5, pad=6)
    ax.tick_params(axis="both", labelsize=9.5)
    ax.grid(True, alpha=0.5)
    ax.set_axisbelow(True)


def panel_label(ax, label: str):
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def method_legend_handles(include_fill=False):
    handles = []
    for m in METHOD_ORDER:
        handles.append(
            Line2D(
                [0], [0],
                color=METHOD_COLOURS[m],
                marker=METHOD_MARKERS[m],
                linewidth=1.9,
                markersize=5,
                label=METHOD_LABELS[m],
            )
        )
    return handles


def save_both(fig: plt.Figure, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[saved] {base}")


def normalise(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    lo = np.nanmin(y)
    hi = np.nanmax(y)
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return np.zeros_like(y)
    return (y - lo) / span


def canonical_method(value: str) -> str:
    s = str(value).strip()
    if s in METHOD_ORDER:
        return s
    s2 = s.lower().replace("_", "-")
    mapping = {
        "l0": "L0",
        "l1-sq": "L1-sq",
        "l1 squared": "L1-sq",
        "l1-squared": "L1-sq",
        "l1sq": "L1-sq",
        "l1-abs": "L1-abs",
        "l1 absolute": "L1-abs",
        "l1-absolute": "L1-abs",
        "l2": "L2",
        "l2-energy": "L2-energy",
        "l2 energy": "L2-energy",
        "auto-dcov": "auto-dcov",
        "auto distance covariance": "auto-dcov",
        "wass-sliced": "wass-sliced",
        "wasserstein": "wass-sliced",
        "wasserstein-delay": "wass-sliced",
    }
    return mapping.get(s2, s)


def weighted_quantile(values, quantiles, sample_weight=None):
    values = np.asarray(values)
    quantiles = np.asarray(quantiles)
    if sample_weight is None:
        sample_weight = np.ones(len(values))
    sample_weight = np.asarray(sample_weight)
    sorter = np.argsort(values)
    values = values[sorter]
    sample_weight = sample_weight[sorter]
    cumulative = np.cumsum(sample_weight) - 0.5 * sample_weight
    cumulative /= np.sum(sample_weight)
    return np.interp(quantiles, cumulative, values)


def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    w = weights / weights.sum()
    return float(np.sum(w * values))


def weighted_kde_line(values, weights, grid_points=250, bw=None):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    if bw is None:
        sd = np.sqrt(np.average((values - np.average(values, weights=weights)) ** 2, weights=weights))
        bw = 1.06 * sd * (len(values) ** (-1 / 5))
        if not np.isfinite(bw) or bw <= 0:
            bw = max(np.std(values), 1e-3) * 0.2 + 1e-3
    lo, hi = np.quantile(values, [0.005, 0.995])
    pad = 0.15 * (hi - lo + 1e-6)
    x = np.linspace(lo - pad, hi + pad, grid_points)
    z = (x[:, None] - values[None, :]) / bw
    density = np.exp(-0.5 * z * z) @ weights / (bw * np.sqrt(2 * np.pi))
    return x, density


def find_first(base: Path, candidates: Iterable[str], want="file") -> Path | None:
    for rel in candidates:
        p = base / rel
        if want == "file" and p.is_file():
            return p
        if want == "dir" and p.is_dir():
            return p
    return None


def extract_if_needed(base: Path) -> Path:
    """Find and extract downloaded GSV archives, while reusing older extracted copies."""
    out = base / "thesis_plot_options_gallery" / ".extracted_archives"
    out.mkdir(parents=True, exist_ok=True)

    downloads = Path.home() / "Downloads"
    archive_specs = {
        "gsv_deep_real_results.tar.gz": "gsv_deep_real_results",
        "gsv_scale_ablation_results.tar.gz": "gsv_scale_ablation_results",
    }

    for archive_name, folder_name in archive_specs.items():
        target = out / folder_name
        candidates = [
            base / archive_name,
            downloads / archive_name,
        ]
        source = next((p for p in candidates if p.is_file()), None)
        if source is not None and not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            with tarfile.open(source, "r:gz") as tf:
                try:
                    tf.extractall(target, filter="data")
                except TypeError:
                    tf.extractall(target)
            print(f"[extracted] {source} -> {target}")
    return out


@dataclass
class ControlledLandscape:
    model: str
    grid: np.ndarray
    truth: float
    parameter: str
    title: str
    curves: dict[str, dict[str, np.ndarray]]
    source: Path


def load_controlled_landscapes(base: Path, T: int = 2000) -> list[ControlledLandscape]:
    parallel = base / "parallel_results"
    if not parallel.exists():
        return []
    loaded: list[ControlledLandscape] = []
    for model, meta in CONTROLLED_MODELS.items():
        matches = sorted(parallel.glob(f"snr-landscape__{model}__*T{T}*.npz"))
        if not matches:
            continue
        path = matches[-1]
        with np.load(path, allow_pickle=False) as z:
            grid = np.asarray(z["grid"], dtype=float)
            curves = {}
            for m in METHOD_ORDER:
                key = f"{m}__mean_norm"
                if key not in z.files:
                    continue
                curves[m] = {"mean_norm": np.asarray(z[key], dtype=float)}
                skey = f"{m}__snr"
                if skey in z.files:
                    curves[m]["snr"] = np.asarray(z[skey], dtype=float)
                sekey = f"{m}__snr_se"
                if sekey in z.files:
                    curves[m]["snr_se"] = np.asarray(z[sekey], dtype=float)
        truth = meta["truth"]
        js = path.with_suffix(".json")
        if js.exists():
            try:
                payload = json.loads(js.read_text())
                params = payload.get("params", payload)
                truth = float(params.get("theta0", truth))
            except Exception:
                pass
        loaded.append(
            ControlledLandscape(
                model=model,
                grid=grid,
                truth=truth,
                parameter=meta["parameter"],
                title=meta["title"],
                curves=curves,
                source=path,
            )
        )
    return loaded


def load_crossover_df(base: Path) -> pd.DataFrame | None:
    path = find_first(base, [
        "posterior_full_v3/combined_summary.csv",
        "combined_summary.csv",
        "combined_summary(2).csv",
    ])
    if path is None:
        return None
    df = pd.read_csv(path)
    df = df.copy()
    df["method"] = df["discrepancy"].map(canonical_method)
    return df


def _metadata_root(base: Path, extracted: Path, kind: str) -> Path | None:
    """Locate GSV outputs in the project, the new gallery cache, or the older thesis cache."""
    direct_candidates = [
        base / f"results/{kind}",
        base / f"abc_gsv_hpc/results/{kind}",
    ]
    for p in direct_candidates:
        if p.exists():
            return p

    if kind == "gsv_deep/real":
        candidates = [
            extracted / "gsv_deep_real_results/results/gsv_deep/real",
            base / "thesis_figures/.extracted_result_archives/gsv_deep_real_results/results/gsv_deep/real",
        ]
    elif kind == "gsv_scale_ablation":
        candidates = [
            extracted / "gsv_scale_ablation_results/results/gsv_scale_ablation",
            base / "thesis_figures/.extracted_result_archives/gsv_scale_ablation_results/results/gsv_scale_ablation",
        ]
    else:
        candidates = []

    for p in candidates:
        if p.exists():
            return p
    return None


def load_deep_real_posteriors(base: Path, extracted: Path) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    root = _metadata_root(base, extracted, "gsv_deep/real")
    if root is None:
        return None, {}
    rows = []
    raw = {}
    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        method = canonical_method(method_dir.name)
        meta_path = method_dir / "metadata.json"
        npz_path = method_dir / "smc_result.npz"
        if not meta_path.exists() or not npz_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        npz = np.load(npz_path, allow_pickle=True)
        raw[method] = {"meta": meta, "npz": npz, "path": npz_path}
        for parameter in GSV_PARAMETERS:
            ps = meta.get("posterior_summary", {}).get(parameter, {})
            rows.append({
                "method": method,
                "parameter": parameter,
                "mean": ps.get("mean", np.nan),
                "median": ps.get("median", np.nan),
                "ci_low": ps.get("ci_low", np.nan),
                "ci_high": ps.get("ci_high", np.nan),
                "ci_width": ps.get("ci_width", np.nan),
                "truth": GSV_TRUTH[parameter],
                "elapsed_seconds": meta.get("posterior_summary", {}).get("smc", {}).get("elapsed_seconds", np.nan),
                "final_acceptance_rate": meta.get("posterior_summary", {}).get("smc", {}).get("final_acceptance_rate", np.nan),
                "final_ess": meta.get("posterior_summary", {}).get("smc", {}).get("final_ess", np.nan),
                "populations": meta.get("posterior_summary", {}).get("smc", {}).get("populations", np.nan),
                "total_simulations": meta.get("posterior_summary", {}).get("smc", {}).get("total_simulations", np.nan),
            })
    return (pd.DataFrame(rows) if rows else None), raw


def load_scale_ablation(base: Path, extracted: Path) -> pd.DataFrame | None:
    root = _metadata_root(base, extracted, "gsv_scale_ablation")
    if root is None:
        return None
    rows = []
    for setting in ["with_scale", "without_scale"]:
        sroot = root / setting
        if not sroot.exists():
            continue
        for method_dir in sorted(sroot.iterdir()):
            if not method_dir.is_dir():
                continue
            meta_path = method_dir / "metadata.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            method = canonical_method(meta.get("method", method_dir.name))
            for parameter in GSV_PARAMETERS:
                ps = meta.get("posterior_summary", {}).get(parameter, {})
                rows.append({
                    "scale_setting": setting,
                    "method": method,
                    "parameter": parameter,
                    "mean": ps.get("mean", np.nan),
                    "ci_low": ps.get("ci_low", np.nan),
                    "ci_high": ps.get("ci_high", np.nan),
                    "ci_width": ps.get("ci_width", np.nan),
                    "bias": ps.get("bias", np.nan),
                    "covers_truth": ps.get("covers_truth", np.nan),
                    "truth": ps.get("truth", GSV_TRUTH[parameter]),
                })
    return pd.DataFrame(rows) if rows else None

# -----------------------------------------------------------------------------
# Controlled models: multiple genuinely different figures
# -----------------------------------------------------------------------------


def fig_controlled_reference(landscapes: list[ControlledLandscape], outdir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.94, bottom=0.18, hspace=0.35, wspace=0.16)
    for ax, item, lab in zip(axes.flat, landscapes, "abcd"):
        for m in METHOD_ORDER:
            if m not in item.curves:
                continue
            ax.plot(item.grid, item.curves[m]["mean_norm"], color=METHOD_COLOURS[m], marker=METHOD_MARKERS[m], linewidth=1.8, markersize=3.8, label=METHOD_LABELS[m])
        ax.axvline(item.truth, color="#2B2B2B", linestyle="--", linewidth=1.25)
        style_axis(ax, xlabel=item.parameter, ylabel="Normalised mean distance", title=item.title)
        ax.set_ylim(-0.04, 1.04)
        panel_label(ax, f"({lab})")
    handles = method_legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.03), fontsize=9)
    save_both(fig, outdir / "controlled_01_reference_landscape_grid")


def fig_controlled_split(landscapes: list[ControlledLandscape], outdir: Path):
    # one figure for landscapes, one for snr -- both roomier than the combined layout
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.9), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.18, hspace=0.34, wspace=0.16)
    for ax, item, lab in zip(axes.flat, landscapes, "abcd"):
        for m in METHOD_ORDER:
            if m not in item.curves:
                continue
            ax.plot(item.grid, item.curves[m]["mean_norm"], color=METHOD_COLOURS[m], marker=METHOD_MARKERS[m], linewidth=1.95, markersize=4.1)
        ax.axvline(item.truth, color="#2B2B2B", linestyle="--", linewidth=1.25)
        style_axis(ax, xlabel=item.parameter, ylabel="Normalised mean distance" if ax in axes[:,0] else None, title=item.title)
        ax.set_ylim(-0.04, 1.04)
        panel_label(ax, f"({lab})")
    fig.legend(handles=method_legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.03), fontsize=9)
    save_both(fig, outdir / "controlled_02_landscapes_only")

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.9), sharey=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.18, hspace=0.34, wspace=0.16)
    for ax, item, lab in zip(axes.flat, landscapes, "abcd"):
        for m in METHOD_ORDER:
            if m not in item.curves or "snr" not in item.curves[m]:
                continue
            y = item.curves[m]["snr"]
            ax.plot(item.grid, y, color=METHOD_COLOURS[m], marker=METHOD_MARKERS[m], linewidth=1.95, markersize=4.1)
            if "snr_se" in item.curves[m]:
                se = item.curves[m]["snr_se"]
                ax.fill_between(item.grid, y - 1.96*se, y + 1.96*se, color=METHOD_COLOURS[m], alpha=0.12)
        ax.axvline(item.truth, color="#2B2B2B", linestyle="--", linewidth=1.25)
        ax.axhline(0, color="#888888", linewidth=0.9)
        style_axis(ax, xlabel=item.parameter, ylabel="Separation SNR" if ax in axes[:,0] else None, title=item.title)
        panel_label(ax, f"({lab})")
    fig.legend(handles=method_legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.03), fontsize=9)
    save_both(fig, outdir / "controlled_03_snr_only")


def fig_controlled_method_facets(landscapes: list[ControlledLandscape], outdir: Path):
    # each row = discrepancy, each column = model. Good if you want to compare shape consistency.
    fig, axes = plt.subplots(len(METHOD_ORDER), len(landscapes), figsize=(10.4, 10.8), sharex=False, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.06, hspace=0.42, wspace=0.16)
    for c, item in enumerate(landscapes):
        for r, method in enumerate(METHOD_ORDER):
            ax = axes[r, c]
            if method in item.curves:
                ax.plot(item.grid, item.curves[method]["mean_norm"], color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], linewidth=1.75, markersize=3.2)
            ax.axvline(item.truth, color="#2B2B2B", linestyle="--", linewidth=1.0)
            if r == 0:
                ax.set_title(item.title, fontsize=10.7, pad=4)
            if c == 0:
                ax.set_ylabel(METHOD_LABELS[method], fontsize=9.5)
            if r == len(METHOD_ORDER)-1:
                ax.set_xlabel(item.parameter, fontsize=9.5)
            else:
                ax.set_xlabel("")
            if c != 0:
                ax.set_ylabel("")
            ax.set_ylim(-0.04, 1.04)
            ax.tick_params(labelsize=8.2)
            ax.grid(True, alpha=0.4)
    save_both(fig, outdir / "controlled_04_method_by_model_small_multiples")


def fig_controlled_summary_heatmaps(landscapes: list[ControlledLandscape], outdir: Path):
    # two compact summaries from the full curves: average |SNR| and average normalised distance.
    rows = []
    for item in landscapes:
        mask = np.ones_like(item.grid, dtype=bool)
        mask[np.argmin(np.abs(item.grid - item.truth))] = False
        for method in METHOD_ORDER:
            if method not in item.curves:
                continue
            rows.append({
                "model": CONTROLLED_MODELS[item.model]["short"],
                "method": METHOD_LABELS[method],
                "avg_dist": float(np.mean(item.curves[method]["mean_norm"][mask])),
                "avg_abs_snr": float(np.mean(np.abs(item.curves[method].get("snr", np.full(mask.sum(), np.nan))[mask]))) if "snr" in item.curves[method] else np.nan,
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.2))
    piv1 = df.pivot(index="method", columns="model", values="avg_dist").reindex(index=[METHOD_LABELS[m] for m in METHOD_ORDER])
    piv2 = df.pivot(index="method", columns="model", values="avg_abs_snr").reindex(index=[METHOD_LABELS[m] for m in METHOD_ORDER])
    sns.heatmap(piv1, annot=True, fmt=".2f", cmap="rocket_r", cbar_kws={"shrink":0.85}, ax=axes[0])
    sns.heatmap(piv2, annot=True, fmt=".2f", cmap="viridis", cbar_kws={"shrink":0.85}, ax=axes[1])
    style_axis(axes[0], xlabel="", ylabel="", title="Average normalised distance away from the truth")
    style_axis(axes[1], xlabel="", ylabel="", title="Average absolute separation SNR away from the truth")
    save_both(fig, outdir / "controlled_05_heatmap_summaries")

# -----------------------------------------------------------------------------
# Crossover / posterior study options
# -----------------------------------------------------------------------------


def fig_posterior_reference(df: pd.DataFrame, outdir: Path):
    models = [("BILINEAR", "Bilinear model"), ("GARCH", "GARCH model")]
    metrics = [("rmse_truth", "Parameter RMSE"), ("mean_ci_width", "Mean 90% interval width"), ("coverage_truth", "90% coverage")]
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 7.7), sharex="col")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.94, bottom=0.17, hspace=0.16, wspace=0.16)
    for col, (model, title) in enumerate(models):
        part_model = df[df["model"].astype(str).str.upper() == model]
        Ts = sorted(part_model["T"].unique())
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for method in METHOD_ORDER:
                part = part_model[part_model["method"] == method].sort_values("T")
                if part.empty:
                    continue
                ax.plot(part["T"], part[metric], color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], linewidth=1.9, markersize=4.2)
            if metric == "rmse_truth":
                oracle = part_model[["T", "oracle_rmse_truth"]].drop_duplicates().sort_values("T")
                ax.plot(oracle["T"], oracle["oracle_rmse_truth"], color="#7A7A7A", linestyle="--", linewidth=1.8)
            if metric == "coverage_truth":
                nominal = float(part_model["ci_level"].iloc[0])
                ax.axhline(nominal, color="#2B2B2B", linestyle="--", linewidth=1.15)
                ax.set_ylim(0.75, 1.01)
            ax.set_xscale("log", base=2)
            ax.set_xticks(Ts)
            ax.set_xticklabels([str(int(t)) for t in Ts])
            style_axis(ax, xlabel=r"Time-series length, $T$" if row == 2 else None, ylabel=ylabel if col == 0 else None, title=title if row == 0 else None)
    handles = method_legend_handles() + [
        Line2D([0],[0], color="#7A7A7A", linestyle="--", linewidth=1.8, label="Oracle"),
        Line2D([0],[0], color="#2B2B2B", linestyle="--", linewidth=1.15, label="Nominal coverage"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.03), fontsize=8.7)
    save_both(fig, outdir / "posterior_01_reference_linegrid")


def fig_posterior_heatmaps(df: pd.DataFrame, outdir: Path):
    for model in ["BILINEAR", "GARCH"]:
        sub = df[df["model"].astype(str).str.upper() == model].copy()
        if sub.empty:
            continue

        # The longer reader-facing label "Integrated ECF profile" needs more
        # horizontal room than the legacy label. Keep method labels on the first
        # panel only; repeating them on all three panels causes collisions with
        # the neighbouring colour bars.
        fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))
        fig.subplots_adjust(left=0.16, right=0.985, top=0.90, bottom=0.16, wspace=0.34)

        metrics = [
            ("rmse_truth", "RMSE", "rocket_r"),
            ("mean_ci_width", "Mean interval width", "mako_r"),
            ("coverage_truth", "Coverage", "viridis"),
        ]

        for panel, (ax, (metric, title, cmap)) in enumerate(zip(axes, metrics)):
            piv = sub.pivot(index="method", columns="T", values=metric).reindex(index=METHOD_ORDER)
            piv.index = [METHOD_LABELS[m] for m in piv.index]

            sns.heatmap(
                piv,
                annot=True,
                fmt=".3f",
                cmap=cmap,
                yticklabels=True if panel == 0 else False,
                cbar_kws={"shrink": 0.85, "pad": 0.02},
                ax=ax,
            )

            if panel == 0:
                ax.tick_params(axis="y", labelrotation=0)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)

            style_axis(
                ax,
                xlabel=r"$T$",
                ylabel="",
                title=f"{CONTROLLED_MODELS['BILINEAR']['short'] if model=='BILINEAR' else CONTROLLED_MODELS['GARCH']['short']}: {title}",
            )

        save_both(fig, outdir / f"posterior_02_{model.lower()}_heatmaps")


def fig_posterior_rank_bumps(df: pd.DataFrame, outdir: Path):
    # rank trajectories over T for each metric
    for model in ["BILINEAR", "GARCH"]:
        sub = df[df["model"].astype(str).str.upper() == model].copy()
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), sharey=True)
        metrics = [("rmse_truth", True, "RMSE rank"), ("mean_ci_width", True, "Interval-width rank"), ("coverage_truth", False, "Coverage rank")]
        for ax, (metric, ascending, title) in zip(axes, metrics):
            ranks = []
            for T, part in sub.groupby("T"):
                part = part[["method", metric]].copy().sort_values(metric, ascending=ascending)
                part["rank"] = np.arange(1, len(part) + 1)
                part["T"] = T
                ranks.append(part)
            rank_df = pd.concat(ranks, ignore_index=True)
            for method in METHOD_ORDER:
                part = rank_df[rank_df["method"] == method].sort_values("T")
                ax.plot(part["T"], part["rank"], color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], linewidth=1.8, markersize=4.2)
            ax.invert_yaxis()
            ax.set_yticks(range(1, len(METHOD_ORDER)+1))
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(sub["T"].unique()))
            ax.set_xticklabels([str(int(t)) for t in sorted(sub["T"].unique())])
            style_axis(ax, xlabel=r"$T$", ylabel="Rank (1 = best)" if ax is axes[0] else None, title=title)
        fig.suptitle(f"{model.title()} posterior study: ranking trajectories across sample size", y=1.03, fontsize=12)
        fig.legend(handles=method_legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
        save_both(fig, outdir / f"posterior_03_{model.lower()}_rank_bumps")


def fig_posterior_endpoint_dotplots(df: pd.DataFrame, outdir: Path, T_focus=2000):
    sub = df[df["T"] == T_focus].copy()
    if sub.empty:
        return
    for model in ["BILINEAR", "GARCH"]:
        part = sub[sub["model"].astype(str).str.upper() == model].copy()
        if part.empty:
            continue
        part["method_label"] = part["method"].map(METHOD_LABELS)
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
        metrics = [("rmse_truth", "RMSE"), ("mean_ci_width", "Mean 90% interval width"), ("coverage_truth", "Coverage")]
        for ax, (metric, title) in zip(axes, metrics):
            order = part.sort_values(metric, ascending=(metric != "coverage_truth"))["method_label"]
            sns.pointplot(data=part, x=metric, y="method_label", order=order, linestyle="none", color="#2E3440", errorbar=None, ax=ax)
            for i, (_, row) in enumerate(part.set_index("method_label").loc[order].reset_index().iterrows()):
                ax.scatter(row[metric], i, s=80, color=METHOD_COLOURS[[k for k,v in METHOD_LABELS.items() if v==row['method_label']][0]], zorder=3)
            if metric == "coverage_truth":
                nominal = float(part["ci_level"].iloc[0])
                ax.axvline(nominal, color="#222222", linestyle="--", linewidth=1.1)
            style_axis(ax, xlabel=title, ylabel="" if ax is not axes[0] else "", title=title)
        fig.suptitle(f"{model.title()} at T = {T_focus}: method comparison", y=1.02, fontsize=12)
        save_both(fig, outdir / f"posterior_04_{model.lower()}_dotplots_T{T_focus}")

# -----------------------------------------------------------------------------
# GSV scale ablation options
# -----------------------------------------------------------------------------


def fig_scale_ablation_forest(df: pd.DataFrame, outdir: Path):
    plot_df = df.copy()
    plot_df["setting_label"] = plot_df["scale_setting"].map({"with_scale":"With scale channel", "without_scale":"Without scale channel"})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.985, top=0.90, bottom=0.14, wspace=0.07)
    for ax, parameter, lab in zip(axes, GSV_PARAMETERS, "abc"):
        part = plot_df[plot_df["parameter"] == parameter].copy()
        # stable ordering by method then setting
        y_labels = []
        for method in METHOD_ORDER:
            for setting in ["with_scale", "without_scale"]:
                sub = part[(part["method"] == method) & (part["scale_setting"] == setting)]
                if sub.empty:
                    continue
                row = sub.iloc[0]
                y_labels.append((METHOD_LABELS[method], setting, row))
        ypos = np.arange(len(y_labels))[::-1]
        for y, (mlab, setting, row) in zip(ypos, y_labels):
            col = METHOD_COLOURS[[m for m,v in METHOD_LABELS.items() if v==mlab][0]]
            marker = "o" if setting == "with_scale" else "s"
            ax.hlines(y, row["ci_low"], row["ci_high"], color=col, linewidth=2.1, alpha=0.95)
            ax.scatter(row["mean"], y, color=col, marker=marker, s=48, zorder=3)
        ax.axvline(GSV_TRUTH[parameter], color="#222222", linestyle="--", linewidth=1.2)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{mlab} ({'with' if setting=='with_scale' else 'without'})" for mlab, setting, _ in y_labels], fontsize=8.4)
        style_axis(ax, xlabel=GSV_PARAMETER_LABELS[parameter], ylabel="" if ax is not axes[0] else "", title=GSV_PARAMETER_TITLES[parameter])
        panel_label(ax, f"({lab})")
    save_both(fig, outdir / "gsv_scale_01_forest_intervals")


def fig_scale_ablation_delta(df: pd.DataFrame, outdir: Path):
    # show what adding the scale channel changes.
    piv = df.pivot_table(index=["method", "parameter"], columns="scale_setting", values=["ci_width", "bias"], aggfunc="first")
    rows = []
    for (method, parameter), vals in piv.iterrows():
        rows.append({
            "method": method,
            "parameter": parameter,
            "delta_width": vals.get(("ci_width", "with_scale"), np.nan) - vals.get(("ci_width", "without_scale"), np.nan),
            "delta_abs_bias": abs(vals.get(("bias", "with_scale"), np.nan)) - abs(vals.get(("bias", "without_scale"), np.nan)),
        })
    dd = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2))
    piv1 = dd.pivot(index="method", columns="parameter", values="delta_width").reindex(index=METHOD_ORDER)
    piv2 = dd.pivot(index="method", columns="parameter", values="delta_abs_bias").reindex(index=METHOD_ORDER)
    piv1.index = [METHOD_LABELS[m] for m in piv1.index]
    piv2.index = [METHOD_LABELS[m] for m in piv2.index]
    sns.heatmap(piv1, annot=True, fmt="+.3f", center=0, cmap="coolwarm", ax=axes[0], cbar_kws={"shrink":0.82})
    sns.heatmap(piv2, annot=True, fmt="+.3f", center=0, cmap="coolwarm", ax=axes[1], cbar_kws={"shrink":0.82})
    style_axis(axes[0], title="Change in interval width (with - without)")
    style_axis(axes[1], title="Change in absolute bias (with - without)")
    save_both(fig, outdir / "gsv_scale_02_delta_heatmaps")


def fig_scale_ablation_paired(df: pd.DataFrame, outdir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.6), sharey=True)
    for ax, parameter in zip(axes, GSV_PARAMETERS):
        part = df[df["parameter"] == parameter].copy()
        ypos = np.arange(len(METHOD_ORDER))
        for i, method in enumerate(METHOD_ORDER):
            sub = part[part["method"] == method].set_index("scale_setting")
            if not {"with_scale", "without_scale"}.issubset(sub.index):
                continue
            x1 = sub.loc["without_scale", "ci_width"]
            x2 = sub.loc["with_scale", "ci_width"]
            ax.plot([x1, x2], [i, i], color=METHOD_COLOURS[method], linewidth=2.0)
            ax.scatter([x1], [i], marker="s", s=55, color=METHOD_COLOURS[method], zorder=3)
            ax.scatter([x2], [i], marker="o", s=55, color=METHOD_COLOURS[method], zorder=3)
        ax.set_yticks(ypos)
        ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
        ax.invert_yaxis()
        style_axis(ax, xlabel="Mean 90% interval width", ylabel="" if ax is not axes[0] else "", title=GSV_PARAMETER_TITLES[parameter])
    handles = [
        Line2D([0],[0], marker='s', color='black', linestyle='None', label='Without scale channel'),
        Line2D([0],[0], marker='o', color='black', linestyle='None', label='With scale channel'),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=9)
    save_both(fig, outdir / "gsv_scale_03_paired_width_comparison")

# -----------------------------------------------------------------------------
# Deep S&P 500 / real-data options
# -----------------------------------------------------------------------------


def fig_sp500_forest(df: pd.DataFrame, outdir: Path):
    """Empirical S&P 500 intervals; no known parameter truth is shown."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.9), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.90, bottom=0.14, wspace=0.07)
    for ax, parameter, lab in zip(axes, GSV_PARAMETERS, "abc"):
        part = df[df["parameter"] == parameter].copy()
        part["method_label"] = part["method"].map(METHOD_LABELS)
        part = part.set_index("method").loc[[m for m in METHOD_ORDER if m in set(part["method"]) ]].reset_index()
        ypos = np.arange(len(part))[::-1]
        for y, (_, row) in zip(ypos, part.iterrows()):
            m = row["method"]
            ax.hlines(y, row["ci_low"], row["ci_high"], color=METHOD_COLOURS[m], linewidth=2.15)
            ax.scatter(row["mean"], y, color=METHOD_COLOURS[m], marker=METHOD_MARKERS[m], s=58, zorder=3)
        ax.set_yticks(ypos)
        ax.set_yticklabels(part["method_label"], fontsize=9)
        style_axis(ax, xlabel=GSV_PARAMETER_LABELS[parameter], ylabel="" if ax is not axes[0] else "", title=GSV_PARAMETER_TITLES[parameter])
        panel_label(ax, f"({lab})")
    save_both(fig, outdir / "sp500_01_posterior_interval_forest")


def fig_sp500_densities(df: pd.DataFrame, raw: dict[str, Any], outdir: Path):
    """Empirical weighted marginals; no simulated-truth lines are drawn."""
    # weighted marginal densities for each parameter
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.17, wspace=0.20)
    for ax, parameter, lab in zip(axes, GSV_PARAMETERS, "abc"):
        p_idx = GSV_PARAMETERS.index(parameter)
        for method in METHOD_ORDER:
            if method not in raw:
                continue
            npz = raw[method]["npz"]
            particles = np.asarray(npz["particles"])
            weights = np.asarray(npz["weights"])
            x, y = weighted_kde_line(particles[:, p_idx], weights)
            ax.plot(x, y, color=METHOD_COLOURS[method], linewidth=2.0, label=METHOD_LABELS[method])
        style_axis(ax, xlabel=GSV_PARAMETER_LABELS[parameter], ylabel="Density" if ax is axes[0] else None, title=GSV_PARAMETER_TITLES[parameter])
        panel_label(ax, f"({lab})")
    fig.legend(handles=method_legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), fontsize=8.9)
    save_both(fig, outdir / "sp500_02_weighted_marginal_densities")


def fig_sp500_pairwise(raw: dict[str, Any], outdir: Path, methods=("L2", "L2-energy", "auto-dcov", "L1-abs")):
    """Empirical joint posteriors; no simulated-truth lines are drawn."""
    available = [m for m in methods if m in raw]
    if not available:
        return
    for method in available:
        npz = raw[method]["npz"]
        particles = np.asarray(npz["particles"])
        weights = np.asarray(npz["weights"])
        w = weights / weights.sum()
        sample_n = min(700, len(w))
        idx = np.random.default_rng(2026).choice(len(w), size=sample_n, replace=True, p=w)
        sample = particles[idx]
        sdf = pd.DataFrame(sample, columns=GSV_PARAMETERS)
        g = sns.PairGrid(sdf, vars=GSV_PARAMETERS, height=2.4, diag_sharey=False)
        g.map_upper(sns.scatterplot, s=12, alpha=0.45, color=METHOD_COLOURS[method], edgecolor=None)
        g.map_lower(sns.kdeplot, fill=True, levels=5, thresh=0.05, color=METHOD_COLOURS[method], alpha=0.65)
        g.map_diag(sns.kdeplot, fill=True, color=METHOD_COLOURS[method], alpha=0.6)
        # No vertical or horizontal "truth" lines: these are empirical S&P 500
        # posteriors, so the data-generating GSV parameter vector is unknown.
        g.fig.suptitle(f"S&P 500 deep fit: joint posterior geometry for {METHOD_LABELS[method]}", y=1.02, fontsize=12)
        save_both(g.fig, outdir / f"sp500_03_pairplot_{method}")


def fig_sp500_smc_diagnostics(df: pd.DataFrame, raw: dict[str, Any], outdir: Path):
    # summary diagnostics from the SMC runs: epsilon path, ESS path, acceptance path.
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for method in METHOD_ORDER:
        if method not in raw:
            continue
        npz = raw[method]["npz"]
        eps = np.asarray(npz["epsilons"], dtype=float)
        ess = np.asarray(npz["ess"], dtype=float)
        acc = np.asarray(npz["acceptance_rates"], dtype=float)
        pop = np.arange(1, len(eps)+1)
        axes[0].plot(pop, eps, color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], linewidth=1.8, markersize=4)
        axes[1].plot(pop, ess, color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], linewidth=1.8, markersize=4)
        axes[2].plot(pop, acc, color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], linewidth=1.8, markersize=4)
    style_axis(axes[0], xlabel="Population", ylabel="Epsilon", title="Tolerance schedule")
    style_axis(axes[1], xlabel="Population", ylabel="ESS", title="Effective sample size")
    style_axis(axes[2], xlabel="Population", ylabel="Acceptance rate", title="Acceptance schedule")
    fig.legend(handles=method_legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=8.9)
    save_both(fig, outdir / "sp500_04_smc_diagnostics")

# -----------------------------------------------------------------------------
# Gallery / contact sheets
# -----------------------------------------------------------------------------


def make_contact_sheet(image_paths: list[Path], outpath: Path, title: str):
    import matplotlib.image as mpimg
    if not image_paths:
        return
    n = len(image_paths)
    cols = 2
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 4.2))
    axes = np.atleast_1d(axes).ravel()
    for ax, path in zip(axes, image_paths):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(path.stem, fontsize=10)
        ax.axis("off")
    for ax in axes[len(image_paths):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14, y=0.995)
    save_both(fig, outpath)

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main():
    base = Path(__file__).resolve().parent.parent
    extracted = extract_if_needed(base)
    outroot = base / "thesis_plot_options_gallery"
    outroot.mkdir(exist_ok=True)

    controlled_dir = outroot / "01_controlled_models"
    posterior_dir = outroot / "02_bilinear_garch_posteriors"
    scale_dir = outroot / "03_gsv_scale_ablation"
    sp500_dir = outroot / "04_sp500_deep_real"
    sheets_dir = outroot / "99_contact_sheets"
    for d in [controlled_dir, posterior_dir, scale_dir, sp500_dir, sheets_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1) Controlled models
    landscapes = load_controlled_landscapes(base, T=2000)
    if landscapes:
        fig_controlled_reference(landscapes, controlled_dir)
        fig_controlled_split(landscapes, controlled_dir)
        fig_controlled_method_facets(landscapes, controlled_dir)
        fig_controlled_summary_heatmaps(landscapes, controlled_dir)
    else:
        print("[skip] controlled-model figures: could not find parallel_results/snr-landscape__*T2000*.npz")

    # 2) Bilinear/GARCH posterior study
    cross = load_crossover_df(base)
    if cross is not None and not cross.empty:
        fig_posterior_reference(cross, posterior_dir)
        fig_posterior_heatmaps(cross, posterior_dir)
        fig_posterior_rank_bumps(cross, posterior_dir)
        fig_posterior_endpoint_dotplots(cross, posterior_dir, T_focus=2000)
    else:
        print("[skip] crossover figures: could not find combined_summary.csv")

    # 3) Scale ablation
    scale_df = load_scale_ablation(base, extracted)
    if scale_df is not None and not scale_df.empty:
        fig_scale_ablation_forest(scale_df, scale_dir)
        fig_scale_ablation_delta(scale_df, scale_dir)
        fig_scale_ablation_paired(scale_df, scale_dir)
    else:
        print("[skip] scale-ablation figures: no scale-ablation results found")

    # 4) Deep real-data results
    deep_df, deep_raw = load_deep_real_posteriors(base, extracted)
    if deep_df is not None and not deep_df.empty:
        fig_sp500_forest(deep_df, sp500_dir)
        fig_sp500_densities(deep_df, deep_raw, sp500_dir)
        fig_sp500_pairwise(deep_raw, sp500_dir)
        fig_sp500_smc_diagnostics(deep_df, deep_raw, sp500_dir)
    else:
        print("[skip] deep real-data figures: no deep real-data results found")

    # Contact sheets for easy browsing.
    for folder in [controlled_dir, posterior_dir, scale_dir, sp500_dir]:
        pngs = sorted(folder.glob("*.png"))
        if pngs:
            make_contact_sheet(pngs, sheets_dir / f"{folder.name}_sheet", title=folder.name.replace("_", " ").title())

    readme = outroot / "README.txt"
    readme.write_text(textwrap.dedent(f"""
        Thesis plot options gallery created in:
            {outroot}

        Each figure is saved as both PDF and PNG.

        Recommendation:
        - Use PDF in Overleaf for almost all of these figures.
        - Use PNG only for fast browsing / Quick Look.

        Folder structure:
        - 01_controlled_models: alternative ways to show the AR/Bilinear/GARCH/GJR landscape evidence.
        - 02_bilinear_garch_posteriors: alternative ways to show the repeated posterior study.
        - 03_gsv_scale_ablation: different views of the with-vs-without-scale comparison.
        - 04_sp500_deep_real: interval, density, pairwise, and SMC-diagnostic views.
        - 99_contact_sheets: quick comparison sheets so you do not need to open every file manually.
    """).strip() + "\n")

    print(f"\nDone. Open: {outroot}")
    print("Start with the contact sheets in 99_contact_sheets/.")


if __name__ == "__main__":
    main()
