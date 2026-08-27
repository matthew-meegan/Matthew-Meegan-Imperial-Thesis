#!/usr/bin/env python3
"""Create a consistent, publication-quality figure set for the thesis.

The script is designed to be placed in the ``figures/`` directory of this repository and
run without editing:

    python make_all_thesis_figures.py

It searches the saved outputs already produced by the controlled-model and GSV
experiments, rebuilds every thesis figure with one common visual style, and
writes them to:

    thesis_figures/main/
    thesis_figures/supplementary/

Both PDF (preferred for Overleaf) and high-resolution PNG versions are saved.
A ``figure_manifest.csv`` and ``README.txt`` record which figures were created,
which source files were used, and which figures could not yet be produced.

Typical alternatives
--------------------
Run from another directory:

    python make_all_thesis_figures.py \
        --root "/path/to/repository"

Search an additional folder containing downloaded HPC result archives:

    python make_all_thesis_figures.py \
        --extra-root ~/Downloads

Run directly on the Imperial HPC GSV project:

    python make_all_thesis_figures.py \
        --root ~/abc_gsv_hpc \
        --gsv-root ~/abc_gsv_hpc

Require all six figures currently referenced in the Methods/Results draft:

    python make_all_thesis_figures.py --strict

The script intentionally does not fabricate missing results. If a result has not
been copied from the HPC, the corresponding figure is skipped and the exact
expected source is reported at the end.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import sys
import tarfile
import textwrap
import warnings
import zipfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

# Headless-safe on the HPC and in ordinary terminal sessions.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None

try:
    from scipy.stats import gaussian_kde
except Exception:  # pragma: no cover - scatter fallback remains available
    gaussian_kde = None


# -----------------------------------------------------------------------------
# Global thesis style
# -----------------------------------------------------------------------------

METHOD_ORDER = [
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
    "L1-sq": "L1-squared",
    "L1-abs": "L1-absolute",
    "L2": "Full Level 2",
    "L2-energy": "Integrated ECF profile",
    "auto-dcov": "auto-dCov",
    "wass-sliced": "Wasserstein",
}

# This is the same colour logic as the landscape/SNR figure the thesis already
# uses. It is colour-blind conscious, has strong print contrast, and is retained
# across every figure so the reader learns one visual language.
METHOD_COLOURS = {
    "L0": "#005AB5",
    "L1-sq": "#D64D00",
    "L1-abs": "#7B1FA2",
    "L2": "#00823C",
    "L2-energy": "#00A6D6",
    "auto-dcov": "#E69F00",
    "wass-sliced": "#444444",
}

METHOD_MARKERS = {
    "L0": "o",
    "L1-sq": "s",
    "L1-abs": "^",
    "L2": "D",
    "L2-energy": "P",
    "auto-dcov": "X",
    "wass-sliced": "v",
}

PARAMETERS = ["pi", "phi", "sigma_eta"]
PARAMETER_LABELS = {
    "pi": r"$\pi$",
    "phi": r"$\phi$",
    "sigma_eta": r"$\sigma_\eta$",
}
PARAMETER_TITLES = {
    "pi": r"Volatility level, $\pi$",
    "phi": r"Persistence, $\phi$",
    "sigma_eta": r"Volatility innovation, $\sigma_\eta$",
}
GSV_TRUTH = {"pi": 0.1850340372, "phi": 0.9, "sigma_eta": 0.363}

CONTROLLED_MODELS = {
    "AR1": {
        "title": "AR(1) control",
        "parameter": r"$\phi$",
        "parameter_plain": "phi",
        "truth": 0.50,
    },
    "BILINEAR": {
        "title": "Bilinear (white, nonlinear)",
        "parameter": r"$b$",
        "parameter_plain": "b",
        "truth": 0.50,
    },
    "GARCH": {
        "title": "GARCH (symmetric)",
        "parameter": r"$\alpha$",
        "parameter_plain": "alpha",
        "truth": 0.08,
    },
    "GJR": {
        "title": "GJR-GARCH (leverage)",
        "parameter": r"$\gamma$",
        "parameter_plain": "gamma",
        "truth": 0.12,
    },
}

MAIN_REQUIRED_IDS = {
    "01_controlled_identification_landscapes_T2000",
    "02_bilinear_garch_posterior_performance",
    "03_gsv_one_at_a_time_identification",
    "04_gsv_joint_posterior_ridge",
    "05_gsv_scale_ablation_intervals",
    "06_sp500_deep_posterior_intervals",
}


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------


def canonical_method(value: Any) -> str:
    """Map variations used across old and new output files to one method key."""
    raw = str(value).strip()
    key = raw.lower().replace("_", "-").replace(" ", "-")
    key = re.sub(r"-+", "-", key)
    aliases = {
        "l0": "L0",
        "level-0": "L0",
        "l1-sq": "L1-sq",
        "l1-squared": "L1-sq",
        "level-1-x2": "L1-sq",
        "level-1-(x2)": "L1-sq",
        "l1-abs": "L1-abs",
        "l1-absolute": "L1-abs",
        "level-1-abs": "L1-abs",
        "l2": "L2",
        "full-l2": "L2",
        "level-2": "L2",
        "l2-energy": "L2-energy",
        "level-2-energy": "L2-energy",
        "auto-dcov": "auto-dcov",
        "autodcov": "auto-dcov",
        "auto-distance-covariance": "auto-dcov",
        "wasserstein": "wass-sliced",
        "wass": "wass-sliced",
        "wass-sliced": "wass-sliced",
        "sliced-wasserstein": "wass-sliced",
    }
    return aliases.get(key, raw)


def configure_matplotlib() -> None:
    """Apply a consistent publication style without changing any calculations."""
    if sns is not None:
        sns.set_theme(context="paper", style="whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9.7,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#303030",
            "axes.facecolor": "white",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D5D5D5",
            "grid.alpha": 0.55,
            "grid.linewidth": 0.55,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.98,
            "legend.facecolor": "white",
            "legend.edgecolor": "#C8C8C8",
            "lines.linewidth": 1.65,
            "lines.markersize": 4.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    )


def polish_axis(ax: plt.Axes, *, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, which="major")
    ax.minorticks_off()
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.85)
        spine.set_color("#333333")
    ax.tick_params(direction="out", length=3.5, pad=3, colors="#222222")
    ax.set_facecolor("white")


def add_panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        -0.10,
        1.055,
        text,
        transform=ax.transAxes,
        fontsize=9.3,
        fontweight="bold",
        va="top",
        ha="left",
    )


def plot_method_line(
    ax: plt.Axes,
    x: Sequence[float],
    y: Sequence[float],
    method: str,
    *,
    label: str | None = None,
    linewidth: float = 1.65,
    markersize: float = 3.8,
    alpha: float = 1.0,
    zorder: float = 3.0,
) -> Line2D:
    """Draw one method consistently; the supplied values are not transformed."""
    colour = METHOD_COLOURS[method]
    line = ax.plot(
        x,
        y,
        color=colour,
        linestyle="-",
        linewidth=linewidth,
        marker=METHOD_MARKERS[method],
        markersize=markersize,
        markerfacecolor=colour,
        markeredgecolor="white",
        markeredgewidth=0.55,
        alpha=alpha,
        label=METHOD_LABELS[method] if label is None else label,
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )[0]
    line.set_path_effects([pe.Stroke(linewidth=linewidth + 0.7, foreground="white", alpha=0.35), pe.Normal()])
    return line


def style_legend(legend: Any) -> None:
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_linewidth(0.8)
    frame.set_edgecolor("#C8C8C8")
    frame.set_facecolor("white")


def weighted_quantile(
    values: np.ndarray,
    quantiles: Sequence[float],
    weights: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if weights is None:
        return np.quantile(values, quantiles)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights >= 0)
    values, weights = values[mask], weights[mask]
    if len(values) == 0 or weights.sum() <= 0:
        return np.full_like(quantiles, np.nan, dtype=float)
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    return np.interp(quantiles, cumulative, values)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return float(np.sum(weights * values))


def weighted_corr(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights >= 0)
    x, y, weights = x[mask], y[mask], weights[mask]
    if len(x) < 2 or weights.sum() <= 0:
        return float("nan")
    weights = weights / weights.sum()
    mx, my = np.sum(weights * x), np.sum(weights * y)
    vx = np.sum(weights * (x - mx) ** 2)
    vy = np.sum(weights * (y - my) ** 2)
    if vx <= 0 or vy <= 0:
        return float("nan")
    cov = np.sum(weights * (x - mx) * (y - my))
    return float(cov / np.sqrt(vx * vy))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def flatten_sources(paths: Iterable[Path | str]) -> str:
    return " | ".join(str(p) for p in paths)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


# -----------------------------------------------------------------------------
# Discovery, archive extraction and reporting
# -----------------------------------------------------------------------------


@dataclass
class FigureRecord:
    figure_id: str
    section: str
    status: str
    title: str
    outputs: str = ""
    sources: str = ""
    notes: str = ""


class Finder:
    """Locate result files across the local project, HPC copy and extracted bundles."""

    def __init__(self, roots: Sequence[Path]):
        deduped: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            root = root.expanduser().resolve()
            key = str(root)
            if root.exists() and key not in seen:
                deduped.append(root)
                seen.add(key)
        self.roots = deduped

    @lru_cache(maxsize=None)
    def find_suffix(self, relative: str, kind: str = "any") -> Path | None:
        rel = Path(relative)
        parts = rel.parts

        def acceptable(path: Path) -> bool:
            if kind == "file":
                return path.is_file()
            if kind == "dir":
                return path.is_dir()
            return path.exists()

        # Cheap exact checks first.
        for root in self.roots:
            candidate = root / rel
            if acceptable(candidate):
                return candidate

        # Then search by the final name and verify the entire suffix.
        name = rel.name
        for root in self.roots:
            try:
                matches = root.rglob(name)
                for path in matches:
                    if len(path.parts) >= len(parts) and tuple(path.parts[-len(parts) :]) == parts:
                        if acceptable(path):
                            return path
            except (OSError, PermissionError):
                continue
        return None

    def find_glob(self, pattern: str, preferred_subdir: str | None = None) -> list[Path]:
        found: list[Path] = []
        for root in self.roots:
            bases = [root]
            if preferred_subdir is not None:
                direct = root / preferred_subdir
                if direct.exists():
                    bases.insert(0, direct)
            for base in bases:
                try:
                    found.extend(p for p in base.glob(pattern) if p.is_file())
                except (OSError, PermissionError):
                    pass
                if base == root:
                    try:
                        found.extend(p for p in root.rglob(pattern) if p.is_file())
                    except (OSError, PermissionError):
                        pass
        unique = {str(p.resolve()): p.resolve() for p in found}
        return sorted(unique.values(), key=lambda p: (p.stat().st_mtime, str(p)))


class FigureBuilder:
    def __init__(
        self,
        root: Path,
        gsv_root: Path,
        outdir: Path,
        formats: Sequence[str],
        dpi: int,
        strict: bool,
        extra_roots: Sequence[Path],
        ridge_methods: Sequence[str],
        auto_extract_archives: bool,
    ) -> None:
        self.root = root.expanduser().resolve()
        self.gsv_root = gsv_root.expanduser().resolve()
        self.outdir = outdir.expanduser().resolve()
        self.main_dir = self.outdir / "main"
        self.supp_dir = self.outdir / "supplementary"
        self.cache_dir = self.outdir / ".extracted_result_archives"
        self.formats = tuple(fmt.lower().lstrip(".") for fmt in formats)
        self.dpi = int(dpi)
        self.strict = strict
        self.ridge_methods = [canonical_method(m) for m in ridge_methods]
        self.records: list[FigureRecord] = []

        for directory in (self.outdir, self.main_dir, self.supp_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)

        initial_roots = [self.root, self.gsv_root, *extra_roots]
        if auto_extract_archives:
            initial_roots.extend(self._extract_known_archives(initial_roots))
        self.finder = Finder(initial_roots)

    def _extract_known_archives(self, roots: Sequence[Path]) -> list[Path]:
        """Extract small downloaded GSV result bundles into a private cache."""
        scan_bases: list[Path] = []
        for path in [*roots, Path.home() / "Downloads"]:
            path = path.expanduser()
            if path.exists() and path not in scan_bases:
                scan_bases.append(path)

        archives: list[Path] = []
        patterns = (
            "gsv_*results*.tar.gz",
            "gsv_*results*.tgz",
            "gsv_*results*.zip",
            "gsv_deep_*.tar.gz",
            "gsv_deep_*.zip",
        )
        for base in scan_bases:
            for pattern in patterns:
                try:
                    archives.extend(p for p in base.glob(pattern) if p.is_file())
                except (OSError, PermissionError):
                    continue

        extracted: list[Path] = []
        for archive in sorted({p.resolve() for p in archives}):
            target = self.cache_dir / safe_name(archive.name.replace(".tar.gz", "").replace(".tgz", "").replace(".zip", ""))
            marker = target / ".source_archive.json"
            stamp = {"path": str(archive), "size": archive.stat().st_size, "mtime": archive.stat().st_mtime}
            current = None
            if marker.exists():
                try:
                    current = read_json(marker)
                except Exception:
                    current = None
            if current != stamp:
                if target.exists():
                    shutil.rmtree(target)
                target.mkdir(parents=True, exist_ok=True)
                try:
                    if archive.name.endswith((".tar.gz", ".tgz")):
                        self._safe_extract_tar(archive, target)
                    elif archive.name.endswith(".zip"):
                        self._safe_extract_zip(archive, target)
                    marker.write_text(json.dumps(stamp, indent=2))
                except Exception as exc:
                    warnings.warn(f"Could not extract {archive}: {exc}")
                    shutil.rmtree(target, ignore_errors=True)
                    continue
            extracted.append(target)
        return extracted

    @staticmethod
    def _safe_extract_tar(archive: Path, target: Path) -> None:
        target_resolved = target.resolve()
        with tarfile.open(archive, "r:*") as handle:
            for member in handle.getmembers():
                destination = (target / member.name).resolve()
                if target_resolved not in destination.parents and destination != target_resolved:
                    raise ValueError(f"Unsafe path in archive: {member.name}")
            handle.extractall(target)

    @staticmethod
    def _safe_extract_zip(archive: Path, target: Path) -> None:
        target_resolved = target.resolve()
        with zipfile.ZipFile(archive) as handle:
            for name in handle.namelist():
                destination = (target / name).resolve()
                if target_resolved not in destination.parents and destination != target_resolved:
                    raise ValueError(f"Unsafe path in archive: {name}")
            handle.extractall(target)

    def save_figure(
        self,
        fig: plt.Figure,
        figure_id: str,
        title: str,
        section: str,
        sources: Sequence[Path | str],
        notes: str = "",
        status: str = "created",
    ) -> list[Path]:
        directory = self.main_dir if section == "main" else self.supp_dir
        outputs: list[Path] = []
        for fmt in self.formats:
            path = directory / f"{figure_id}.{fmt}"
            kwargs: dict[str, Any] = {"bbox_inches": "tight"}
            if fmt == "png":
                kwargs["dpi"] = self.dpi
            fig.savefig(path, **kwargs)
            outputs.append(path)
        plt.close(fig)
        self.records.append(
            FigureRecord(
                figure_id=figure_id,
                section=section,
                status=status,
                title=title,
                outputs=flatten_sources(outputs),
                sources=flatten_sources(sources),
                notes=notes,
            )
        )
        print(f"[created] {figure_id}")
        return outputs

    def skip(
        self,
        figure_id: str,
        title: str,
        section: str,
        notes: str,
        sources: Sequence[Path | str] = (),
        status: str = "missing",
    ) -> None:
        self.records.append(
            FigureRecord(
                figure_id=figure_id,
                section=section,
                status=status,
                title=title,
                sources=flatten_sources(sources),
                notes=notes,
            )
        )
        print(f"[{status}] {figure_id}: {notes}")

    def write_report(self) -> None:
        frame = pd.DataFrame([asdict(record) for record in self.records])
        frame.to_csv(self.outdir / "figure_manifest.csv", index=False)

        created = frame[frame["status"].isin(["created", "fallback"])] if not frame.empty else frame
        missing = frame[~frame["status"].isin(["created", "fallback"])] if not frame.empty else frame
        lines = [
            "THESIS FIGURE BUILD REPORT",
            "=" * 79,
            f"Project root: {self.root}",
            f"GSV root:     {self.gsv_root}",
            f"Output:       {self.outdir}",
            "",
            f"Created/fallback figures: {len(created)}",
            f"Missing/skipped figures:  {len(missing)}",
            "",
        ]
        for record in self.records:
            lines.append(f"[{record.status.upper():8s}] {record.figure_id}")
            lines.append(f"  {record.title}")
            if record.outputs:
                lines.append(f"  Outputs: {record.outputs}")
            if record.sources:
                lines.append(f"  Sources: {record.sources}")
            if record.notes:
                lines.append(textwrap.fill(record.notes, width=76, initial_indent="  Note: ", subsequent_indent="        "))
            lines.append("")
        (self.outdir / "README.txt").write_text("\n".join(lines))

        required_status = {
            record.figure_id: record.status
            for record in self.records
            if record.figure_id in MAIN_REQUIRED_IDS
        }
        missing_required = [
            fid for fid in sorted(MAIN_REQUIRED_IDS)
            if required_status.get(fid) not in {"created"}
        ]
        if missing_required:
            print("\nMain-text figures still missing or only available as fallback:")
            for figure_id in missing_required:
                print(f"  - {figure_id}")
        if self.strict and missing_required:
            raise SystemExit(
                "Strict mode: not all six current main-text figures could be created. "
                "See thesis_figures/README.txt."
            )


# -----------------------------------------------------------------------------
# Figure 1: controlled-model identification landscapes and supplementary SNR
# -----------------------------------------------------------------------------


def _load_controlled_landscape(builder: FigureBuilder, model: str, T: int) -> tuple[dict[str, Any], Path] | None:
    candidates = builder.finder.find_glob(
        f"snr-landscape__{model}__*T{T}*.npz",
        preferred_subdir="parallel_results",
    )
    if not candidates:
        return None
    path = candidates[-1]
    with np.load(path, allow_pickle=False) as data:
        if "grid" not in data.files:
            raise ValueError(f"Landscape file lacks grid: {path}")
        grid = np.asarray(data["grid"], dtype=float)
        curves: dict[str, dict[str, np.ndarray]] = {}
        for method in METHOD_ORDER:
            keys = {
                "mean_norm": f"{method}__mean_norm",
                "snr": f"{method}__snr",
                "snr_se": f"{method}__snr_se",
            }
            if keys["mean_norm"] not in data.files:
                continue
            curves[method] = {
                name: np.asarray(data[key], dtype=float)
                for name, key in keys.items()
                if key in data.files
            }

    meta = CONTROLLED_MODELS[model].copy()
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        try:
            payload = read_json(sidecar)
            params = payload.get("params", payload)
            meta["truth"] = float(params.get("theta0", meta["truth"]))
            meta["parameter_plain"] = str(params.get("param", meta["parameter_plain"]))
        except Exception:
            pass
    return {"model": model, "T": T, "grid": grid, "curves": curves, **meta}, path


def build_controlled_landscape_figures(builder: FigureBuilder, T: int = 2000) -> None:
    figure_id = f"01_controlled_identification_landscapes_T{T}"
    title = "Identification landscapes across the four controlled models"
    loaded: list[tuple[dict[str, Any], Path]] = []
    for model in CONTROLLED_MODELS:
        result = _load_controlled_landscape(builder, model, T)
        if result is not None:
            loaded.append(result)

    if len(loaded) != len(CONTROLLED_MODELS):
        missing = [m for m in CONTROLLED_MODELS if not any(item[0]["model"] == m for item in loaded)]
        builder.skip(
            figure_id,
            title,
            "main",
            "Missing controlled landscape NPZ files for: " + ", ".join(missing)
            + f". Expected under parallel_results/ with T={T}.",
            sources=[path for _, path in loaded],
        )
        return

    # Main-text figure. The saved mean_norm arrays are used unchanged.
    fig, axes = plt.subplots(2, 2, figsize=(8.15, 6.15), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.955, bottom=0.165, hspace=0.31, wspace=0.14)
    for ax, (result, _), letter in zip(axes.flat, loaded, "abcd"):
        grid = result["grid"]
        for method in METHOD_ORDER:
            curve = result["curves"].get(method)
            if curve is None or "mean_norm" not in curve:
                continue
            plot_method_line(ax, grid, curve["mean_norm"], method)
        ax.axvline(result["truth"], color="#252525", linestyle="--", linewidth=1.25, zorder=2)
        ax.set_title(result["title"], pad=6)
        ax.set_xlabel(result["parameter"])
        if letter in ("a", "c"):
            ax.set_ylabel("Normalised mean distance")
        ax.set_ylim(-0.035, 1.045)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        polish_axis(ax)
        add_panel_label(ax, f"({letter})")

    handles = [
        Line2D(
            [0], [0],
            color=METHOD_COLOURS[m],
            marker=METHOD_MARKERS[m],
            markerfacecolor=METHOD_COLOURS[m],
            markeredgecolor="white",
            markeredgewidth=0.55,
            linewidth=1.65,
            markersize=4.3,
            label=METHOD_LABELS[m],
        )
        for m in METHOD_ORDER
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.025),
        columnspacing=1.35,
        handlelength=2.15,
        handletextpad=0.55,
    )
    style_legend(legend)
    builder.save_figure(
        fig,
        figure_id,
        title,
        "main",
        sources=[path for _, path in loaded],
        notes="The saved mean_norm arrays are plotted directly. Each discrepancy remains normalised separately exactly as in the original analysis.",
    )

    # Supplementary figure: same scientific content, now with SNR panels.
    supp_id = f"S01_controlled_landscapes_and_snr_T{T}"
    fig, axes = plt.subplots(4, 2, figsize=(8.25, 10.75))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.975, bottom=0.09, hspace=0.39, wspace=0.14)
    for row, (result, _) in enumerate(loaded):
        grid = result["grid"]
        ax_l, ax_r = axes[row]
        for method in METHOD_ORDER:
            curve = result["curves"].get(method)
            if curve is None:
                continue
            if "mean_norm" in curve:
                plot_method_line(ax_l, grid, curve["mean_norm"], method, linewidth=1.45, markersize=3.2)
            if "snr" in curve:
                plot_method_line(ax_r, grid, curve["snr"], method, linewidth=1.45, markersize=3.2)
                if "snr_se" in curve:
                    lo = curve["snr"] - 1.96 * curve["snr_se"]
                    hi = curve["snr"] + 1.96 * curve["snr_se"]
                    ax_r.fill_between(grid, lo, hi, color=METHOD_COLOURS[method], alpha=0.10, linewidth=0, zorder=1)
        for ax in (ax_l, ax_r):
            ax.axvline(result["truth"], color="#252525", linestyle="--", linewidth=1.2, zorder=2)
            ax.set_xlabel(result["parameter"])
            polish_axis(ax)
        ax_l.set_ylim(-0.035, 1.045)
        ax_l.yaxis.set_major_locator(MaxNLocator(6))
        ax_l.set_ylabel("Normalised mean distance")
        ax_r.axhline(0.0, color="#777777", linewidth=0.8, zorder=1)
        ax_r.set_ylabel("Separation SNR")
        ax_l.set_title(f"{result['title']}: identification landscape", pad=5)
        ax_r.set_title(f"{result['title']}: separation SNR", pad=5)

    legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.018),
        columnspacing=1.35,
        handlelength=2.15,
    )
    style_legend(legend)
    builder.save_figure(
        fig,
        supp_id,
        "Controlled-model landscapes and separation SNR",
        "supplementary",
        sources=[path for _, path in loaded],
    )


# -----------------------------------------------------------------------------
# Figure 2: repeated Bilinear/GARCH posterior performance
# -----------------------------------------------------------------------------


def find_crossover_csv(builder: FigureBuilder) -> Path | None:
    for relative in (
        "posterior_full_v3/combined_summary.csv",
        "abc_gsv_hpc/inputs/existing_crossover/combined_summary.csv",
        "inputs/existing_crossover/combined_summary.csv",
        "combined_summary.csv",
    ):
        path = builder.finder.find_suffix(relative, "file")
        if path is not None:
            return path
    return None


def build_crossover_figure(builder: FigureBuilder) -> None:
    figure_id = "02_bilinear_garch_posterior_performance"
    title = "Repeated Bilinear and GARCH ABC posterior performance"
    csv_path = find_crossover_csv(builder)
    if csv_path is None:
        builder.skip(
            figure_id,
            title,
            "main",
            "Could not find posterior_full_v3/combined_summary.csv.",
        )
        return

    df = pd.read_csv(csv_path)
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
        builder.skip(figure_id, title, "main", f"CSV is missing columns: {sorted(missing)}", [csv_path])
        return
    df = df.copy()
    df["method"] = df["discrepancy"].map(canonical_method)

    models = [("BILINEAR", "Bilinear model"), ("GARCH", "GARCH model")]
    metrics = [
        ("rmse_truth", "Parameter RMSE"),
        ("mean_ci_width", "Mean 90% interval width"),
        ("coverage_truth", "90% coverage"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(8.2, 7.45), sharex="col")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.93, bottom=0.15, hspace=0.14, wspace=0.16)

    for col, (model, model_title) in enumerate(models):
        model_df = df[df["model"].astype(str).str.upper() == model]
        if model_df.empty:
            continue
        T_values = sorted(model_df["T"].unique())
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for method in METHOD_ORDER:
                part = model_df[model_df["method"] == method].sort_values("T")
                if part.empty:
                    continue
                plot_method_line(
                    ax,
                    part["T"],
                    part[metric],
                    method,
                    linewidth=1.55,
                    markersize=4.0,
                )

            if metric == "rmse_truth":
                oracle = model_df[["T", "oracle_rmse_truth"]].drop_duplicates().sort_values("T")
                ax.plot(
                    oracle["T"], oracle["oracle_rmse_truth"],
                    color="#7A7A7A", linestyle="--", linewidth=1.9, label="Oracle"
                )
            elif metric == "coverage_truth":
                nominal = float(model_df["ci_level"].iloc[0])
                ax.axhline(nominal, color="#222222", linestyle="--", linewidth=1.35, label="Nominal coverage")
                ax.set_ylim(0.75, 1.015)

            ax.set_xscale("log", base=2)
            ax.set_xticks(T_values)
            ax.set_xticklabels([str(int(value)) for value in T_values])
            ax.set_ylabel(ylabel if col == 0 else "")
            polish_axis(ax)
            if row == 0:
                ax.set_title(model_title, fontsize=12.0)
            if row == 2:
                ax.set_xlabel(r"Time-series length, $T$")

    handles = [
        Line2D([0], [0], color=METHOD_COLOURS[m], marker=METHOD_MARKERS[m], linewidth=1.8, markersize=5, label=METHOD_LABELS[m])
        for m in METHOD_ORDER
    ]
    handles.extend(
        [
            Line2D([0], [0], color="#7A7A7A", linestyle="--", linewidth=1.9, label="Oracle"),
            Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.35, label="Nominal coverage"),
        ]
    )
    legend = fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.025), columnspacing=1.05, handlelength=2.0)
    style_legend(legend)
    fig.suptitle("Repeated ABC posterior comparison across sample size", fontsize=10.9, fontweight="bold", y=0.985)
    builder.save_figure(fig, figure_id, title, "main", [csv_path])


# -----------------------------------------------------------------------------
# Figure 3: GSV one-at-a-time identification
# -----------------------------------------------------------------------------


def load_gsv_landscape_long(builder: FigureBuilder) -> tuple[pd.DataFrame | None, list[Path]]:
    csv_path = builder.finder.find_suffix("results/analysis/gsv_extensions/landscape_long.csv", "file")
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        return df, [csv_path]

    landscape_root = builder.finder.find_suffix("results/gsv_landscape", "dir")
    if landscape_root is None:
        return None, []

    rows: list[dict[str, Any]] = []
    sources: list[Path] = []
    for method in METHOD_ORDER:
        for parameter in PARAMETERS:
            base = landscape_root / method / parameter
            npz_path = base / "landscape.npz"
            meta_path = base / "summary.json"
            if not npz_path.exists() or not meta_path.exists():
                continue
            meta = read_json(meta_path)
            with np.load(npz_path, allow_pickle=False) as data:
                grid = np.asarray(data["grid"], dtype=float)
                mean = np.asarray(data["mean_distance"], dtype=float)
                se = np.asarray(data["se_distance"], dtype=float) if "se_distance" in data.files else np.zeros_like(mean)
            for g, m, s in zip(grid, mean, se):
                rows.append(
                    {
                        "method": method,
                        "parameter": parameter,
                        "grid_value": float(g),
                        "mean_distance": float(m),
                        "se_distance": float(s),
                        "truth": float(meta.get("truth", GSV_TRUTH[parameter])),
                    }
                )
            sources.extend([npz_path, meta_path])
    return (pd.DataFrame(rows) if rows else None), sources


def build_gsv_identification_figure(builder: FigureBuilder) -> None:
    figure_id = "03_gsv_one_at_a_time_identification"
    title = "GSV one-at-a-time identification landscapes"
    df, sources = load_gsv_landscape_long(builder)

    if df is not None and not df.empty:
        required = {"method", "parameter", "grid_value", "mean_distance"}
        if required.issubset(df.columns):
            df = df.copy()
            df["method"] = df["method"].map(canonical_method)
            fig, axes = plt.subplots(1, 3, figsize=(8.3, 3.45))
            fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.23, wspace=0.18)
            for panel, (ax, parameter) in enumerate(zip(axes, PARAMETERS)):
                part = df[df["parameter"] == parameter]
                for method in METHOD_ORDER:
                    method_df = part[part["method"] == method].sort_values("grid_value")
                    if method_df.empty:
                        continue
                    y = method_df["mean_distance"].to_numpy(dtype=float)
                    span = float(np.nanmax(y) - np.nanmin(y))
                    if not np.isfinite(span) or span <= 0:
                        span = 1.0
                    y_norm = (y - np.nanmin(y)) / span
                    x = method_df["grid_value"].to_numpy(dtype=float)
                    plot_method_line(
                        ax,
                        x,
                        y_norm,
                        method,
                        linewidth=1.45,
                        markersize=3.4,
                    )
                    if "se_distance" in method_df.columns:
                        se = method_df["se_distance"].to_numpy(dtype=float) / span
                        ax.fill_between(x, y_norm - 1.96 * se, y_norm + 1.96 * se, color=METHOD_COLOURS[method], alpha=0.10, linewidth=0)
                truth_values = part["truth"].dropna().unique() if "truth" in part.columns else []
                truth = float(truth_values[0]) if len(truth_values) else GSV_TRUTH[parameter]
                ax.axvline(truth, color="#222222", linestyle="--", linewidth=1.45)
                ax.set_title(PARAMETER_TITLES[parameter])
                ax.set_xlabel(PARAMETER_LABELS[parameter])
                ax.set_ylabel("Normalised mean calibrated distance" if panel == 0 else "")
                ax.set_ylim(-0.04, 1.05)
                polish_axis(ax)
                add_panel_label(ax, f"({chr(97 + panel)})")

            handles = [
                Line2D([0], [0], color=METHOD_COLOURS[m], marker=METHOD_MARKERS[m], linewidth=1.8, markersize=5, label=METHOD_LABELS[m])
                for m in METHOD_ORDER
            ]
            legend = fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.025), columnspacing=1.2, handlelength=2.0)
            style_legend(legend)
            builder.save_figure(
                fig,
                figure_id,
                title,
                "main",
                sources,
                notes="Each method is normalised separately within each parameter panel; ribbons show Monte Carlo uncertainty when available.",
            )
            return

    # Fallback: the meeting-output CSV contains only argmins, not full curves.
    fallback = builder.finder.find_suffix("meeting_outputs/gsv_identification_landscapes.csv", "file")
    if fallback is None:
        fallback = builder.finder.find_suffix("gsv_identification_landscapes.csv", "file")
    if fallback is not None:
        argmins = pd.read_csv(fallback)
        required = {"method", "parameter", "argmin"}
        if required.issubset(argmins.columns):
            argmins = argmins.copy()
            argmins["method"] = argmins["method"].map(canonical_method)
            fig, axes = plt.subplots(1, 3, figsize=(8.25, 3.35), constrained_layout=True)
            y = np.arange(len(METHOD_ORDER))
            for panel, (ax, parameter) in enumerate(zip(axes, PARAMETERS)):
                part = argmins[argmins["parameter"] == parameter].set_index("method")
                for i, method in enumerate(METHOD_ORDER):
                    if method not in part.index:
                        continue
                    ax.scatter(float(part.loc[method, "argmin"]), i, color=METHOD_COLOURS[method], marker=METHOD_MARKERS[method], s=38, edgecolor="white", linewidth=0.7, zorder=3)
                truth = float(part["truth"].dropna().iloc[0]) if "truth" in part and not part["truth"].dropna().empty else GSV_TRUTH[parameter]
                ax.axvline(truth, color="#222222", linestyle="--", linewidth=1.45)
                ax.set_yticks(y)
                ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER] if panel == 0 else [])
                ax.invert_yaxis()
                ax.set_title(PARAMETER_TITLES[parameter])
                ax.set_xlabel("Distance-minimising value")
                polish_axis(ax, grid_axis="x")
            fallback_id = figure_id + "_argmin_fallback"
            builder.save_figure(
                fig,
                fallback_id,
                "GSV distance-minimising values (fallback diagnostic)",
                "main",
                [fallback],
                notes="This fallback shows argmins only. Copy results/gsv_landscape from the HPC to create the full landscape curves required by the thesis placeholder.",
                status="fallback",
            )
            builder.skip(
                figure_id,
                title,
                "main",
                "Only the argmin summary was available. The fallback diagnostic was created, but full landscape.npz files are needed for the final figure.",
                [fallback],
                status="fallback-required",
            )
            return

    builder.skip(
        figure_id,
        title,
        "main",
        "Could not find results/gsv_landscape/<method>/<parameter>/landscape.npz or landscape_long.csv. Copy the GSV landscape results from the HPC.",
    )


# -----------------------------------------------------------------------------
# Figure 4: weighted GSV joint posterior ridge
# -----------------------------------------------------------------------------


def find_gsv_simulation_result(builder: FigureBuilder, method: str) -> tuple[Path | None, str]:
    for relative, label in (
        (f"results/gsv_deep/simulation/{method}/smc_result.npz", "deep"),
        (f"results/gsv_sim/{method}/dataset_000/smc_result.npz", "sentinel"),
    ):
        path = builder.finder.find_suffix(relative, "file")
        if path is not None:
            return path, label
    return None, "missing"


def load_particles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        particles = np.asarray(data["particles"], dtype=float)
        weights = np.asarray(data["weights"], dtype=float)
    if particles.ndim != 2 or particles.shape[1] < 3:
        raise ValueError(f"Expected particles with at least three columns: {path}")
    weights = np.maximum(weights, 0)
    if weights.sum() <= 0:
        weights = np.ones(len(particles)) / len(particles)
    else:
        weights /= weights.sum()
    return particles, weights


def _density_grid(x: np.ndarray, y: np.ndarray, weights: np.ndarray, xlim: tuple[float, float], ylim: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if gaussian_kde is None or len(x) < 25:
        return None
    try:
        sample = np.vstack([x, y])
        kde = gaussian_kde(sample, weights=weights, bw_method="scott")
        gx = np.linspace(xlim[0], xlim[1], 100)
        gy = np.linspace(ylim[0], ylim[1], 100)
        xx, yy = np.meshgrid(gx, gy)
        zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        return xx, yy, zz
    except Exception:
        return None


def _plot_weighted_density(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    colour: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    density = _density_grid(x, y, weights, xlim, ylim)
    if density is not None:
        xx, yy, zz = density
        positive = zz[np.isfinite(zz) & (zz > 0)]
        if len(positive) > 10:
            levels = np.unique(np.quantile(positive, [0.45, 0.65, 0.80, 0.90, 0.96, 0.99]))
            if len(levels) >= 2:
                cmap = LinearSegmentedColormap.from_list("method_density", ["#FFFFFF", colour])
                ax.contourf(xx, yy, zz, levels=np.r_[levels, zz.max() * 1.001], cmap=cmap, alpha=0.92)
                ax.contour(xx, yy, zz, levels=levels[1:], colors=[colour], linewidths=0.65, alpha=0.65)
                return
    # Robust fallback.
    scale = weights / max(weights.max(), 1e-12)
    ax.scatter(x, y, s=5 + 35 * scale, color=colour, alpha=0.20, linewidths=0)


def build_gsv_ridge_figure(builder: FigureBuilder) -> None:
    figure_id = "04_gsv_joint_posterior_ridge"
    title = "Joint GSV posterior ridge"
    results: dict[str, tuple[np.ndarray, np.ndarray, Path, str]] = {}
    for method in builder.ridge_methods:
        path, source_type = find_gsv_simulation_result(builder, method)
        if path is None:
            continue
        try:
            particles, weights = load_particles(path)
            results[method] = (particles, weights, path, source_type)
        except Exception as exc:
            warnings.warn(f"Could not load {path}: {exc}")

    if len(results) < 2:
        builder.skip(
            figure_id,
            title,
            "main",
            "Need at least two simulated GSV SMC result files. Expected results/gsv_deep/simulation/<method>/smc_result.npz on the HPC.",
            [item[2] for item in results.values()],
        )
        return

    methods = [m for m in builder.ridge_methods if m in results]
    all_phi = np.concatenate([results[m][0][:, 1] for m in methods])
    all_pi = np.concatenate([results[m][0][:, 0] for m in methods])
    all_sigma = np.concatenate([results[m][0][:, 2] for m in methods])
    phi_lim = tuple(weighted_quantile(all_phi, [0.002, 0.998]))
    pi_lim = tuple(weighted_quantile(all_pi, [0.002, 0.998]))
    sigma_lim = tuple(weighted_quantile(all_sigma, [0.002, 0.998]))

    def padded(bounds: tuple[float, float], truth: float) -> tuple[float, float]:
        lo, hi = min(bounds[0], truth), max(bounds[1], truth)
        pad = 0.06 * max(hi - lo, 1e-3)
        return lo - pad, hi + pad

    phi_lim = padded(phi_lim, GSV_TRUTH["phi"])
    pi_lim = padded(pi_lim, GSV_TRUTH["pi"])
    sigma_lim = padded(sigma_lim, GSV_TRUTH["sigma_eta"])

    fig, axes = plt.subplots(2, len(methods), figsize=(2.15 * len(methods), 5.0))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.15, hspace=0.24, wspace=0.15)
    if len(methods) == 1:
        axes = np.asarray(axes).reshape(2, 1)

    source_types = set()
    for col, method in enumerate(methods):
        particles, weights, _, source_type = results[method]
        source_types.add(source_type)
        colour = METHOD_COLOURS[method]
        pairs = [
            (particles[:, 1], particles[:, 2], phi_lim, sigma_lim, GSV_TRUTH["phi"], GSV_TRUTH["sigma_eta"], r"$\phi$", r"$\sigma_\eta$"),
            (particles[:, 0], particles[:, 2], pi_lim, sigma_lim, GSV_TRUTH["pi"], GSV_TRUTH["sigma_eta"], r"$\pi$", r"$\sigma_\eta$"),
        ]
        for row, (x, y, xlim, ylim, tx, ty, xlabel, ylabel) in enumerate(pairs):
            ax = axes[row, col]
            _plot_weighted_density(ax, x, y, weights, colour, xlim, ylim)
            ax.scatter(tx, ty, marker="X", s=58, color="#111111", edgecolor="white", linewidth=0.7, zorder=6)
            ax.scatter(weighted_mean(x, weights), weighted_mean(y, weights), marker="o", s=34, facecolor="white", edgecolor=colour, linewidth=1.4, zorder=6)
            corr = weighted_corr(x, y, weights)
            ax.text(
                0.04, 0.95, rf"$r_w={corr:.2f}$",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=8.8,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#D0D0D0", "alpha": 0.92},
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel if col == 0 else "")
            polish_axis(ax)
            if row == 0:
                ax.set_title(METHOD_LABELS[method])

    source_label = "deep fits" if source_types == {"deep"} else "deep/sentinel fits"
    fig.suptitle(
        "Simulated GSV joint posterior structure",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D([0], [0], marker="X", color="#111111", markeredgecolor="white",
                   markeredgewidth=0.7, linestyle="None", markersize=7, label="True parameter"),
            Line2D([0], [0], marker="o", color="#555555", markerfacecolor="white",
                   linestyle="None", markersize=6, label="Weighted posterior mean"),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.018),
    )
    builder.save_figure(
        fig,
        figure_id,
        title,
        "main",
        sources=[results[m][2] for m in methods],
        notes="The main figure uses representative methods to keep the ridge visible. Change --ridge-methods to alter the columns.",
    )


# -----------------------------------------------------------------------------
# Figure 5: scale-channel ablation
# -----------------------------------------------------------------------------


def load_scale_ablation(builder: FigureBuilder) -> tuple[pd.DataFrame | None, list[Path]]:
    root = builder.finder.find_suffix("results/gsv_scale_ablation", "dir")
    if root is None:
        csv_path = builder.finder.find_suffix("results/analysis/gsv_extensions/scale_ablation.csv", "file")
        if csv_path is not None:
            return pd.read_csv(csv_path), [csv_path]
        return None, []

    rows: list[dict[str, Any]] = []
    sources: list[Path] = []
    for label, include_scale in (("without_scale", False), ("with_scale", True)):
        for method in METHOD_ORDER:
            path = root / label / method / "metadata.json"
            if not path.exists():
                continue
            payload = read_json(path)
            posterior = payload.get("posterior_summary", {})
            for parameter in PARAMETERS:
                summary = posterior.get(parameter)
                if summary is None:
                    continue
                rows.append(
                    {
                        "method": method,
                        "include_scale": include_scale,
                        "parameter": parameter,
                        "mean": float(summary["mean"]),
                        "ci_low": float(summary["ci_low"]),
                        "ci_high": float(summary["ci_high"]),
                    }
                )
            sources.append(path)
    return (pd.DataFrame(rows) if rows else None), sources


def build_scale_ablation_figure(builder: FigureBuilder) -> None:
    figure_id = "05_gsv_scale_ablation_intervals"
    title = "GSV scale-channel ablation"
    df, sources = load_scale_ablation(builder)
    if df is None or df.empty:
        builder.skip(
            figure_id,
            title,
            "main",
            "Could not find the 14 scale-ablation metadata files. Expected results/gsv_scale_ablation/{with_scale,without_scale}/<method>/metadata.json, or the downloaded gsv_scale_ablation_results.tar.gz.",
        )
        return

    df = df.copy()
    df["method"] = df["method"].map(canonical_method)
    fig, axes = plt.subplots(1, 3, figsize=(8.35, 3.85))
    fig.subplots_adjust(left=0.145, right=0.99, top=0.90, bottom=0.20, wspace=0.18)
    y = np.arange(len(METHOD_ORDER))
    offsets = {False: -0.13, True: 0.13}
    styles = {
        False: {"label": "Dependence only", "colour": "#808080", "marker": "o", "mfc": "white"},
        True: {"label": "Dependence + common scale", "colour": "#005AB5", "marker": "s", "mfc": "#005AB5"},
    }

    for panel, (ax, parameter) in enumerate(zip(axes, PARAMETERS)):
        part = df[df["parameter"] == parameter]
        for include_scale in (False, True):
            subset = part[part["include_scale"].astype(bool) == include_scale].set_index("method")
            xs, ys, low, high = [], [], [], []
            for i, method in enumerate(METHOD_ORDER):
                if method not in subset.index:
                    continue
                row = subset.loc[method]
                xs.append(float(row["mean"]))
                ys.append(i + offsets[include_scale])
                low.append(float(row["mean"] - row["ci_low"]))
                high.append(float(row["ci_high"] - row["mean"]))
            style = styles[include_scale]
            ax.errorbar(
                xs,
                ys,
                xerr=np.vstack([low, high]),
                fmt=style["marker"],
                color=style["colour"],
                markerfacecolor=style["mfc"],
                markeredgecolor=style["colour"],
                markeredgewidth=1.2,
                capsize=2.4,
                elinewidth=1.35,
                markersize=4.6,
                label=style["label"],
            )
        ax.axvline(GSV_TRUTH[parameter], color="#222222", linestyle="--", linewidth=1.4)
        if parameter == "pi":
            q = 1.6448536269514722
            ax.axvspan(-q, q, color="#BEBEBE", alpha=0.16, zorder=0)
            ax.text(0.02, 0.02, "Shaded: prior 90% range", transform=ax.transAxes, fontsize=7.2, color="#666666")
        ax.set_yticks(y)
        ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER] if panel == 0 else [])
        ax.invert_yaxis()
        ax.set_title(PARAMETER_TITLES[parameter])
        ax.set_xlabel("")
        polish_axis(ax, grid_axis="x")
        add_panel_label(ax, f"({chr(97 + panel)})")

    handles = [
        Line2D([0], [0], marker="o", color="#808080", markerfacecolor="white", linewidth=1.2, label="Dependence only"),
        Line2D([0], [0], marker="s", color="#005AB5", markerfacecolor="#005AB5", linewidth=1.2, label="Dependence + common scale"),
        Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.4, label="True value"),
    ]
    fig.supxlabel("Posterior mean with central 90% interval", y=0.105, fontsize=9.4)
    legend = fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.015), columnspacing=1.3, handlelength=2.0)
    style_legend(legend)
    builder.save_figure(fig, figure_id, title, "main", sources)


# -----------------------------------------------------------------------------
# Figure 6: deep S&P 500 posterior intervals
# -----------------------------------------------------------------------------


def load_deep_real_posteriors(builder: FigureBuilder) -> tuple[pd.DataFrame | None, list[Path]]:
    rows: list[dict[str, Any]] = []
    sources: list[Path] = []
    deep_root = builder.finder.find_suffix("results/gsv_deep/real", "dir")
    if deep_root is not None:
        for method in METHOD_ORDER:
            if method == "L0":
                continue
            path = deep_root / method / "metadata.json"
            if not path.exists():
                continue
            payload = read_json(path)
            posterior = payload.get("posterior_summary", {})
            for parameter in PARAMETERS:
                summary = posterior.get(parameter)
                if summary is None:
                    continue
                rows.append(
                    {
                        "method": method,
                        "parameter": parameter,
                        "mean": float(summary["mean"]),
                        "ci_low": float(summary["ci_low"]),
                        "ci_high": float(summary["ci_high"]),
                        "source_type": "deep",
                    }
                )
            sources.append(path)

    # Initial L0 sentinel: use the actual metadata when available.
    l0_meta = builder.finder.find_suffix("results/gsv_real/L0/seed_0/metadata.json", "file")
    if l0_meta is not None:
        payload = read_json(l0_meta)
        posterior = payload.get("posterior_summary", {})
        for parameter in PARAMETERS:
            summary = posterior.get(parameter)
            if summary is None:
                continue
            rows.append(
                {
                    "method": "L0",
                    "parameter": parameter,
                    "mean": float(summary["mean"]),
                    "ci_low": float(summary["ci_low"]),
                    "ci_high": float(summary["ci_high"]),
                    "source_type": "initial sentinel",
                }
            )
        sources.append(l0_meta)
    else:
        # The meeting CSV is present in the local ALL_CODE folder in the current project.
        meeting_csv = builder.finder.find_suffix("meeting_outputs/gsv_hpc_meeting_table.csv", "file")
        if meeting_csv is not None:
            meeting = pd.read_csv(meeting_csv)
            if {"branch", "method", "parameter", "mean", "ci_low", "ci_high"}.issubset(meeting.columns):
                l0 = meeting[(meeting["branch"] == "real") & (meeting["method"].map(canonical_method) == "L0")]
                for _, row in l0.iterrows():
                    rows.append(
                        {
                            "method": "L0",
                            "parameter": str(row["parameter"]),
                            "mean": float(row["mean"]),
                            "ci_low": float(row["ci_low"]),
                            "ci_high": float(row["ci_high"]),
                            "source_type": "initial sentinel",
                        }
                    )
                sources.append(meeting_csv)

    return (pd.DataFrame(rows) if rows else None), sources


def build_sp500_interval_figure(builder: FigureBuilder) -> None:
    figure_id = "06_sp500_deep_posterior_intervals"
    title = "Deep S&P 500 GSV posterior intervals"
    df, sources = load_deep_real_posteriors(builder)
    if df is None or df.empty:
        builder.skip(
            figure_id,
            title,
            "main",
            "Could not find deep real-data metadata. Expected results/gsv_deep/real/<method>/metadata.json or the downloaded gsv_deep_real_results.tar.gz.",
        )
        return

    df = df.copy()
    df["method"] = df["method"].map(canonical_method)
    available_methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    if len(available_methods) < 5:
        builder.skip(
            figure_id,
            title,
            "main",
            f"Only {len(available_methods)} methods were found; at least the six completed deep fits are expected.",
            sources,
        )
        return

    fig, axes = plt.subplots(1, 3, figsize=(8.35, 3.75), constrained_layout=False)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.90, bottom=0.18, wspace=0.18)
    y = np.arange(len(available_methods))
    for panel, (ax, parameter) in enumerate(zip(axes, PARAMETERS)):
        part = df[df["parameter"] == parameter].set_index("method")
        for i, method in enumerate(available_methods):
            if method not in part.index:
                continue
            row = part.loc[method]
            mean = float(row["mean"])
            xerr = np.array([[mean - float(row["ci_low"])], [float(row["ci_high"]) - mean]])
            is_initial = str(row.get("source_type", "")) == "initial sentinel"
            colour = "#777777" if is_initial else METHOD_COLOURS[method]
            ax.errorbar(
                mean,
                i,
                xerr=xerr,
                fmt=METHOD_MARKERS[method],
                color=colour,
                markerfacecolor="white" if is_initial else colour,
                markeredgecolor=colour,
                markeredgewidth=1.2,
                markersize=5.4,
                elinewidth=1.35,
                capsize=3.0,
                zorder=3,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(
            [METHOD_LABELS[m] + (" (initial)" if m == "L0" else "") for m in available_methods]
            if panel == 0 else []
        )
        ax.invert_yaxis()
        ax.set_title(PARAMETER_TITLES[parameter])
        ax.set_xlabel("")
        polish_axis(ax, grid_axis="x")
        add_panel_label(ax, f"({chr(97 + panel)})")

    fig.supxlabel("Posterior mean with central 90% interval", y=0.055, fontsize=9.4)
    builder.save_figure(fig, figure_id, title, "main", sources)


# -----------------------------------------------------------------------------
# Optional future figures: generated automatically when the analyses exist
# -----------------------------------------------------------------------------


def build_repeated_gsv_figure(builder: FigureBuilder) -> None:
    figure_id = "07_gsv_repeated_simulation_performance"
    title = "Repeated GSV simulation performance"
    path = builder.finder.find_suffix("results/analysis/gsv_sim/summary.csv", "file")
    if path is None:
        builder.skip(
            figure_id,
            title,
            "main",
            "Not yet available. This will be created automatically after the 350-fit GSV study and analysis/analyse_gsv_simulation.py are complete.",
            status="planned",
        )
        return
    df = pd.read_csv(path)
    required = {"method", "parameter", "rmse", "mean_ci_width", "coverage"}
    if not required.issubset(df.columns):
        builder.skip(figure_id, title, "main", f"Summary CSV is missing columns: {sorted(required - set(df.columns))}", [path])
        return
    df = df.copy()
    df["method"] = df["method"].map(canonical_method)

    fig, axes = plt.subplots(3, 3, figsize=(8.4, 7.0), constrained_layout=True)
    metric_rows = [
        ("rmse", "RMSE", "rmse_ci_low", "rmse_ci_high"),
        ("mean_ci_width", "Mean 90% interval width", None, None),
        ("coverage", "90% coverage", "coverage_ci_low", "coverage_ci_high"),
    ]
    y = np.arange(len(METHOD_ORDER))
    for row_index, (metric, ylabel, low_col, high_col) in enumerate(metric_rows):
        for col_index, parameter in enumerate(PARAMETERS):
            ax = axes[row_index, col_index]
            part = df[df["parameter"] == parameter].set_index("method")
            for i, method in enumerate(METHOD_ORDER):
                if method not in part.index:
                    continue
                value = float(part.loc[method, metric])
                if low_col and high_col and low_col in part.columns and high_col in part.columns:
                    low = float(part.loc[method, low_col])
                    high = float(part.loc[method, high_col])
                    lower_err = value - low
                    upper_err = high - value
                    if lower_err < -1e-12 or upper_err < -1e-12:
                        raise ValueError(
                            f"{metric} estimate for {method}/{parameter} lies outside "
                            f"its reported interval: value={value}, low={low}, high={high}"
                        )
                    xerr = np.array([
                        [max(lower_err, 0.0)],
                        [max(upper_err, 0.0)],
                    ])
                else:
                    xerr = None
                ax.errorbar(
                    value, i, xerr=xerr,
                    fmt=METHOD_MARKERS[method],
                    color=METHOD_COLOURS[method],
                    markerfacecolor=METHOD_COLOURS[method],
                    markeredgewidth=0.0,
                    capsize=2.5,
                    elinewidth=1.1,
                )
            if metric == "coverage":
                ax.axvline(0.90, color="#222222", linestyle="--", linewidth=1.25)
                ax.set_xlim(0.65, 1.015)
            ax.set_yticks(y)
            ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER] if col_index == 0 else [])
            ax.invert_yaxis()
            ax.set_xlabel(ylabel if row_index == 2 else "")
            if row_index == 0:
                ax.set_title(PARAMETER_TITLES[parameter])
            if col_index == 0:
                ax.set_ylabel(ylabel)
            polish_axis(ax, grid_axis="x")
    builder.save_figure(fig, figure_id, title, "main", [path])


def build_predictive_figure(builder: FigureBuilder) -> None:
    figure_id = "08_sp500_posterior_predictive_comparison"
    title = "S&P 500 posterior-predictive comparison"
    path = builder.finder.find_suffix("results/analysis/gsv_real/predictive_comparison.csv", "file")
    if path is None:
        builder.skip(
            figure_id,
            title,
            "main",
            "Not yet available. It will be created automatically after the seven predictive runs and analysis/analyse_gsv_real.py are complete.",
            status="planned",
        )
        return
    df = pd.read_csv(path)
    df["method"] = df["method"].map(canonical_method)
    df = df.set_index("method").reindex(METHOD_ORDER).dropna(how="all")
    if df.empty:
        builder.skip(figure_id, title, "main", "Predictive CSV contains no recognised methods.", [path])
        return

    metrics: list[tuple[str, str, bool]] = []
    if "mean_log_score" in df.columns:
        metrics.append(("mean_log_score", "Mean held-out log score\n(higher is better)", True))
    if "variance_forecast_rmse" in df.columns:
        metrics.append(("variance_forecast_rmse", "Variance-forecast RMSE\n(lower is better)", False))
    if {"ppc_features_inside_90pct", "ppc_features_total"}.issubset(df.columns):
        df["ppc_fraction"] = df["ppc_features_inside_90pct"] / df["ppc_features_total"]
        metrics.append(("ppc_fraction", "PPC features inside 90% band", True))
    if not metrics:
        builder.skip(figure_id, title, "main", "No recognised predictive metrics were found.", [path])
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(2.75 * len(metrics), 3.7), constrained_layout=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(df))
    colours = [METHOD_COLOURS[m] for m in df.index]
    for panel, (ax, (column, label, _)) in enumerate(zip(axes, metrics)):
        ax.barh(y, df[column].to_numpy(), color=colours, edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels([METHOD_LABELS[m] for m in df.index] if panel == 0 else [])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        polish_axis(ax, grid_axis="x")
        add_panel_label(ax, f"({chr(97 + panel)})")
    builder.save_figure(fig, figure_id, title, "main", [path])


def build_pmmh_comparison_figure(builder: FigureBuilder) -> None:
    figure_id = "09_sp500_abc_vs_pmmh"
    title = "S&P 500 ABC and PMMH posterior comparison"
    pmmh_path = builder.finder.find_suffix("results/analysis/pmmh/summary.csv", "file")
    if pmmh_path is None:
        builder.skip(
            figure_id,
            title,
            "main",
            "Not yet available. It will be created automatically after the PMMH chains and analysis/analyse_pmmh.py are complete.",
            status="planned",
        )
        return
    pmmh = pd.read_csv(pmmh_path)

    abc_df, abc_sources = load_deep_real_posteriors(builder)
    if abc_df is None or abc_df.empty:
        canonical = builder.finder.find_suffix("results/analysis/gsv_real/canonical_posteriors.csv", "file")
        if canonical is not None:
            temp = pd.read_csv(canonical).rename(columns={"q05": "ci_low", "q95": "ci_high"})
            abc_df = temp[["method", "parameter", "mean", "ci_low", "ci_high"]]
            abc_sources = [canonical]
    if abc_df is None or abc_df.empty:
        builder.skip(figure_id, title, "main", "PMMH exists but no ABC posterior intervals were found.", [pmmh_path])
        return

    abc_df = abc_df.copy()
    abc_df["method"] = abc_df["method"].map(canonical_method)
    methods = [m for m in METHOD_ORDER if m in set(abc_df["method"])]
    fig, axes = plt.subplots(1, 3, figsize=(8.35, 3.8))
    fig.subplots_adjust(left=0.11, right=0.99, top=0.91, bottom=0.17, wspace=0.16)
    y = np.arange(len(methods))
    for panel, (ax, parameter) in enumerate(zip(axes, PARAMETERS)):
        abc = abc_df[abc_df["parameter"] == parameter].set_index("method")
        ref = pmmh[pmmh["parameter"] == parameter]
        if not ref.empty:
            row = ref.iloc[0]
            ax.axvspan(float(row["q05"]), float(row["q95"]), color="#808080", alpha=0.16)
            ax.axvline(float(row["mean"]), color="#555555", linestyle="--", linewidth=1.4)
        for i, method in enumerate(methods):
            if method not in abc.index:
                continue
            row = abc.loc[method]
            mean = float(row["mean"])
            xerr = np.array([[mean - float(row["ci_low"])], [float(row["ci_high"]) - mean]])
            ax.errorbar(
                mean, i, xerr=xerr,
                fmt=METHOD_MARKERS[method], color=METHOD_COLOURS[method],
                markerfacecolor=METHOD_COLOURS[method], markeredgewidth=0,
                capsize=2.8, elinewidth=1.2,
            )
        ax.set_yticks(y)
        ax.set_yticklabels([METHOD_LABELS[m] for m in methods] if panel == 0 else [])
        ax.invert_yaxis()
        ax.set_title(PARAMETER_TITLES[parameter])
        ax.set_xlabel("Posterior mean and 90% interval")
        polish_axis(ax, grid_axis="x")
        add_panel_label(ax, f"({chr(97 + panel)})")
    fig.legend(
        handles=[
            Line2D([0], [0], color="#555555", linestyle="--", label="PMMH mean"),
            Line2D([0], [0], color="#B0B0B0", linewidth=8, alpha=0.35, label="PMMH 90% interval"),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.018),
    )
    builder.save_figure(fig, figure_id, title, "main", [pmmh_path, *abc_sources])


def build_cost_figure(builder: FigureBuilder) -> None:
    figure_id = "S02_distance_computation_cost"
    title = "Discrepancy computation cost"
    path = builder.finder.find_suffix("poster_tables/distance_cost_benchmark.csv", "file")
    if path is None:
        builder.skip(figure_id, title, "supplementary", "Optional cost benchmark CSV was not found.", status="optional")
        return
    df = pd.read_csv(path)
    method_col = next((c for c in df.columns if c.lower() in {"method", "discrepancy", "name"}), None)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    time_col = next(
        (
            c for c in numeric_cols
            if any(token in c.lower() for token in ("second", "runtime", "time", "elapsed"))
            and not any(token in c.lower() for token in ("sd", "std", "se"))
        ),
        None,
    )
    if method_col is None or time_col is None:
        builder.skip(figure_id, title, "supplementary", "Could not identify method and runtime columns in the cost CSV.", [path])
        return
    df = df.copy()
    df["method"] = df[method_col].map(canonical_method)
    df = df[df["method"].isin(METHOD_ORDER)].set_index("method").reindex(METHOD_ORDER).dropna(subset=[time_col])
    if df.empty:
        builder.skip(figure_id, title, "supplementary", "No recognised discrepancy rows in the cost CSV.", [path])
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.0), constrained_layout=True)
    y = np.arange(len(df))
    values = df[time_col].to_numpy(dtype=float)
    ax.barh(y, values, color=[METHOD_COLOURS[m] for m in df.index], edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS[m] for m in df.index])
    ax.invert_yaxis()
    ax.set_xlabel(time_col.replace("_", " "))
    if np.nanmax(values) / max(np.nanmin(values[values > 0]), 1e-12) > 20:
        ax.set_xscale("log")
    polish_axis(ax, grid_axis="x")
    builder.save_figure(fig, figure_id, title, "supplementary", [path])


# -----------------------------------------------------------------------------
# Command-line interface and orchestration
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    script_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Build all current and planned thesis figures from saved result files.",
    )
    parser.add_argument("--root", type=Path, default=script_root, help="Repository root.")
    parser.add_argument("--gsv-root", type=Path, default=None, help="Root containing the GSV code/results. Defaults to the repository root.")
    parser.add_argument("--extra-root", type=Path, action="append", default=[], help="Additional folder to search, e.g. ~/Downloads. May be repeated.")
    parser.add_argument("--outdir", type=Path, default=None, help="Output directory. Defaults to <root>/thesis_figures.")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"], help="Output formats.")
    parser.add_argument("--dpi", type=int, default=360, help="PNG resolution.")
    parser.add_argument("--T", type=int, default=2000, help="Sample size used for the controlled landscape figure.")
    parser.add_argument(
        "--ridge-methods",
        default="L0,L1-abs,L2,L2-energy",
        help="Comma-separated methods shown in the main GSV ridge figure.",
    )
    parser.add_argument("--strict", action="store_true", help="Exit with an error unless all six current main-text figures are created.")
    parser.add_argument("--no-optional", action="store_true", help="Do not attempt future/optional figures.")
    parser.add_argument("--no-archive-extract", action="store_true", help="Do not auto-extract downloaded GSV result bundles.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    root = args.root.expanduser().resolve()
    if args.gsv_root is not None:
        gsv_root = args.gsv_root.expanduser().resolve()
    elif (root / "abc_gsv_hpc").exists():
        gsv_root = (root / "abc_gsv_hpc").resolve()
    else:
        gsv_root = root
    outdir = args.outdir.expanduser().resolve() if args.outdir is not None else root / "thesis_figures"
    ridge_methods = [item.strip() for item in args.ridge_methods.split(",") if item.strip()]

    builder = FigureBuilder(
        root=root,
        gsv_root=gsv_root,
        outdir=outdir,
        formats=args.formats,
        dpi=args.dpi,
        strict=args.strict,
        extra_roots=args.extra_root,
        ridge_methods=ridge_methods,
        auto_extract_archives=not args.no_archive_extract,
    )

    # Current Methods/Results placeholders.
    build_controlled_landscape_figures(builder, T=args.T)
    build_crossover_figure(builder)
    build_gsv_identification_figure(builder)
    build_gsv_ridge_figure(builder)
    build_scale_ablation_figure(builder)
    build_sp500_interval_figure(builder)

    # These become active automatically once the remaining analyses exist.
    if not args.no_optional:
        build_repeated_gsv_figure(builder)
        build_predictive_figure(builder)
        build_pmmh_comparison_figure(builder)
        build_cost_figure(builder)

    builder.write_report()
    print(f"\nFigure package written to: {builder.outdir}")
    print(f"Manifest: {builder.outdir / 'figure_manifest.csv'}")
    print(f"Report:   {builder.outdir / 'README.txt'}")


if __name__ == "__main__":
    main()
