"""
snr_landscape.py
================
Sampler-free comparison of discrepancies via (a) the identification LANDSCAPE and
(b) a signal-to-noise SEPARATION criterion, evaluated on a theta-grid with Monte
Carlo replication. No ABC sampler is involved, so the comparison isolates the
discrepancies' own resolving power and noise, not sampler tuning.

For a model, sample size T, and discrepancy:
  * draw D observed datasets at the true theta0 (the ABC setting fixes obs and
    varies sims, so the relevant noise is the sim-side noise conditional on obs);
  * for each theta_g on the grid, draw M simulated datasets (shared across the D
    observed datasets -> common random numbers on the sim side);
  * form rho[d, g, m] = distance(prepared(obs_d), sim_{g,m}).

Landscape (averaged over obs and sims):
        mbar[g] = mean_{d,m} rho[d,g,m].
   Minimiser location vs theta0 = bias; curvature at the minimum = identifiability.

Separation / SNR (ABC-relevant: noise is over sims, per fixed obs):
        for each obs d:  m_g^d = mean_m rho,  s_g^d = std_m rho,
        SNR_g^d = (m_g^d - m_{g0}^d) / s_g^d        (g0 = grid index of theta0)
        SNR_g   = mean_d SNR_g^d   (+- std_d / sqrt(D) Monte-Carlo error).
   Higher SNR = better identification of theta_g from theta0. Where two
   discrepancies' SNR curves cross, the better discrepancy changes -- that
   crossing IS the result.

Pre-registered prediction (see models.py): the surface-vs-scalar gap, measured as
SNR(Level 2) - SNR(Integrated ECF profile) holding the Gaussian weight fixed, should be larger on
GJR (leverage, time-irreversible) than on the reversible controls (AR, bilinear,
symmetric GARCH). auto-dCov, being a transpose-symmetric scalar-per-lag object,
is expected to track L2-energy rather than L2 on GJR.
"""
from __future__ import annotations
import os
# Pin BLAS to one thread BEFORE numpy is imported anywhere, so joblib workers do
# not oversubscribe cores (matches the notebooks' CELL 1). Must precede numpy.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import zlib
import numpy as np

from models import MODELS, theta_grid
from discrepancy_registry import build_registry

try:
    from joblib import Parallel, delayed
    _HAVE_JOBLIB = True
except ImportError:
    _HAVE_JOBLIB = False

# Internal registry keys are unchanged so that this script remains compatible
# with the existing saved result files. Only the labels shown in figures are
# changed.
METHOD_ORDER = [
    "L0",
    "L1-sq",
    "L1-abs",
    "L2",
    "L2-energy",
    "auto-dcov",
    "wass-sliced",
]

DISPLAY_LABELS = {
    "L0": "L0",
    "L1-sq": "L1-squared",
    "L1-abs": "L1-absolute",
    "L2": "Level 2",
    "L2-energy": "Integrated ECF profile",
    "auto-dcov": "auto-dCov",
    "wass-sliced": "Sliced Wasserstein",
    "wass-exact": "Exact Wasserstein",
}

PALETTE = {
    "L0": "#005AB5",
    "L1-sq": "#D55E00",
    "L1-abs": "#CC79A7",
    "L2": "#009E73",
    "L2-energy": "#56B4E9",
    "auto-dcov": "#E69F00",
    "wass-sliced": "#4D4D4D",
    "wass-exact": "#8A8A8A",
}

MARKERS = {
    "L0": "o",
    "L1-sq": "s",
    "L1-abs": "D",
    "L2": "^",
    "L2-energy": "v",
    "auto-dcov": "X",
    "wass-sliced": "P",
    "wass-exact": "*",
}


def _seed_for(base_seed, model_key, T, d):
    """Deterministic, independent seed per (model, T, observed-dataset)."""
    mk = zlib.crc32(model_key.encode())
    return np.random.SeedSequence([int(base_seed), int(mk), int(T), int(d)])


def _read_index_raw(result_dir):
    """Read results_index.jsonl as raw nested dicts, bypassing load_index's
    pandas json_normalize (which flattens nested 'params' into dotted column
    names like 'params.T' and breaks any row.get('params') lookup)."""
    import json
    from pathlib import Path
    p = Path(result_dir) / "results_index.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _already_saved(saver, model_key, T, n_grid, D_obs, M_sim):
    """
    True if a snr_landscape result for this exact (model, T, ngrid, D, M)
    already exists in the saver's results_index.jsonl. Lets a rerun resume
    after an interruption (App Nap, crash, manual stop) without redoing
    finished (model, T) blocks.

    NOTE: theta_grid() inserts theta0 into the grid if not already present
    (models.py), so the SAVED 'ngrid' is len(theta_grid(...)), which can be
    one larger than the requested n_grid passed in here. Recompute the
    realized size the same way compute_landscape does, rather than comparing
    against the raw input n_grid directly, or every rerun will mismatch and
    silently never skip.
    """
    realized_n_grid = theta_grid(model_key, n_grid).size
    rows = _read_index_raw(saver.result_dir)
    for row in rows:
        if row.get("experiment") != saver.experiment:
            continue
        if row.get("model") != model_key:
            continue
        p = row.get("params", {}) or {}
        if (p.get("T") == T and p.get("ngrid") == realized_n_grid
                and p.get("D") == D_obs and p.get("M") == M_sim):
            return True
    return False


def _landscape_job(d, model_key, T, M_sim, grid, base_seed,
                   include_exact_wasserstein, include_l2_energy):
    """
    One observed dataset (index d): build its preps once, then score every grid
    point's M simulations with every discrepancy. Returns (d, {key: (G, M) array}).
    Self-contained so joblib workers need not pickle the (lambda-bearing) registry.
    """
    m = MODELS[model_key]
    sim = m["simulate"]; theta0 = m["theta0"]
    reg = build_registry(include_exact_wasserstein, include_l2_energy)
    rng = np.random.default_rng(_seed_for(base_seed, model_key, T, d))

    x_obs = sim(theta0, T, rng)
    preps = {k: e["prepare"](x_obs) for k, e in reg.items()}

    G = grid.size
    rho_d = {k: np.empty((G, M_sim)) for k in reg}
    for g in range(G):
        sims = [sim(grid[g], T, rng) for _ in range(M_sim)]
        for k, e in reg.items():
            dist = e["distance"]; pk = preps[k]; col = rho_d[k][g]
            for mm in range(M_sim):
                col[mm] = dist(pk, sims[mm])
    return d, rho_d


def compute_landscape(model_key, T, D_obs=10, M_sim=40, n_grid=15, seed=20260616,
                      n_jobs=-1, include_exact_wasserstein=False,
                      include_l2_energy=True, verbose=True):
    """
    Parallel over the D observed datasets (joblib, loky). n_jobs=-1 uses all cores;
    n_jobs=1 forces the serial path. Returns the per-discrepancy rho aggregates.
    NOTE: each observed dataset regenerates its own grid simulations (independent
    jobs); all discrepancies still score IDENTICAL sims within a dataset, so the
    cross-discrepancy comparison stays apples-to-apples. Sim-side CRN across
    datasets is traded for embarrassingly-parallel scaling and averaged out by D.
    """
    m = MODELS[model_key]; theta0 = m["theta0"]
    grid = theta_grid(model_key, n_grid)
    g0 = int(np.argmin(np.abs(grid - theta0)))
    reg_labels = {k: e["label"] for k, e in
                  build_registry(include_exact_wasserstein, include_l2_energy).items()}

    args = (model_key, T, M_sim, grid, seed,
            include_exact_wasserstein, include_l2_energy)
    if _HAVE_JOBLIB and n_jobs != 1:
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=5 if verbose else 0)(
            delayed(_landscape_job)(d, *args) for d in range(D_obs))
    else:
        results = [_landscape_job(d, *args) for d in range(D_obs)]

    results.sort(key=lambda t: t[0])                       # order by dataset index
    keys = list(results[0][1].keys())
    rho = {k: np.stack([rd[k] for _, rd in results], axis=0) for k in keys}  # (D,G,M)

    out = {"model": model_key, "T": T, "grid": grid, "theta0": theta0,
           "g0": g0, "param": m["param"], "label": m["label"],
           "D_obs": D_obs, "M_sim": M_sim, "curves": {}}
    for k in keys:
        R = rho[k]                                   # (D, G, M)
        mbar = R.mean(axis=(0, 2))
        cond_mean = R.mean(axis=2)
        cond_sd = R.std(axis=2) + 1e-12
        snr_d = (cond_mean - cond_mean[:, [g0]]) / cond_sd
        snr = snr_d.mean(axis=0)
        snr_se = snr_d.std(axis=0) / np.sqrt(D_obs)
        span = mbar.max() - mbar.min()
        out["curves"][k] = {
            "label": reg_labels[k], "mean": mbar,
            "mean_norm": (mbar - mbar.min()) / (span if span > 0 else 1.0),
            "snr": snr, "snr_se": snr_se,
        }
    return out


def separation_summary(results, offset_frac=0.5):
    """
    Per-discrepancy scalar separations from one landscape result:
      * snr_auc  : mean |SNR| over the grid (overall separating power),
      * snr_at   : SNR at the grid point nearest theta0 + offset_frac*(range to edge).
    Useful for crossover-vs-T plots once several T are computed.
    """
    grid = results["grid"]; g0 = results["g0"]; theta0 = results["theta0"]
    hi = grid.max()
    target = theta0 + offset_frac * (hi - theta0)
    gi = int(np.argmin(np.abs(grid - target)))
    rows = {}
    for k, c in results["curves"].items():
        rows[k] = {"label": c["label"],
                   "snr_auc": float(np.mean(np.abs(c["snr"]))),
                   "snr_at": float(c["snr"][gi]),
                   "theta_at": float(grid[gi])}
    return rows


def plot_models(results_list, savepath=None, *, confidence=0.95):
    """Create the thesis-ready 4x2 landscape/SNR figure.

    The scientific quantities are unchanged:
      * left column: the saved per-method normalised mean distance;
      * right column: the saved separation SNR;
      * ribbons: Monte Carlo uncertainty across observed datasets.

    Only presentation is changed: one shared legend, concise method names,
    larger text, stable method ordering, panel labels and both PDF/PNG output.
    """
    import math
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from pathlib import Path

    if not results_list:
        raise ValueError("No landscape results were supplied to plot_models().")

    order_lookup = {m: i for i, m in enumerate(("AR1", "BILINEAR", "GARCH", "GJR"))}
    results_list = sorted(
        results_list,
        key=lambda res: order_lookup.get(str(res.get("model", "")), 999),
    )

    if confidence == 0.95:
        z_value = 1.959963984540054
    else:
        # Normal approximation without adding a scipy dependency.
        from statistics import NormalDist
        z_value = NormalDist().inv_cdf(0.5 + confidence / 2.0)

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.35,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    nrows = len(results_list)
    fig_height = 2.05 * nrows + 1.30
    fig, axes = plt.subplots(
        nrows,
        2,
        figsize=(7.35, fig_height),
        squeeze=False,
        constrained_layout=False,
    )

    panel_letters = "abcdefghijklmnopqrstuvwxyz"
    model_titles = {
        "AR1": r"AR(1) control",
        "BILINEAR": "Bilinear",
        "GARCH": "GARCH",
        "GJR": "GJR--GARCH",
    }

    for row, res in enumerate(results_list):
        grid = np.asarray(res["grid"])
        theta0 = float(res["theta0"])
        ax_land, ax_snr = axes[row, 0], axes[row, 1]

        available = [key for key in METHOD_ORDER if key in res["curves"]]
        extra = [key for key in res["curves"] if key not in available]
        method_keys = available + extra

        for key in method_keys:
            curve = res["curves"][key]
            colour = PALETTE.get(key)
            marker = MARKERS.get(key, "o")
            label = DISPLAY_LABELS.get(key, curve.get("label", key))

            ax_land.plot(
                grid,
                np.asarray(curve["mean_norm"]),
                color=colour,
                marker=marker,
                markersize=2.8,
                markeredgewidth=0.45,
                markevery=1,
                label=label,
                zorder=3,
            )
            snr = np.asarray(curve["snr"])
            snr_se = np.asarray(curve["snr_se"])
            ax_snr.plot(
                grid,
                snr,
                color=colour,
                marker=marker,
                markersize=2.8,
                markeredgewidth=0.45,
                markevery=1,
                label=label,
                zorder=3,
            )
            ax_snr.fill_between(
                grid,
                snr - z_value * snr_se,
                snr + z_value * snr_se,
                color=colour,
                alpha=0.10,
                linewidth=0,
                zorder=1,
            )

        for ax in (ax_land, ax_snr):
            ax.axvline(
                theta0,
                linestyle="--",
                linewidth=1.15,
                color="black",
                alpha=0.72,
                zorder=2,
            )
            ax.grid(True, which="major", linewidth=0.45, alpha=0.25)
            ax.set_xlabel(res["param"])
            ax.margins(x=0.025)
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)

        ax_snr.axhline(0.0, color="0.45", linewidth=0.7, zorder=2)
        ax_land.set_ylabel("Normalised mean distance")
        ax_snr.set_ylabel("Separation SNR")

        model_title = model_titles.get(str(res.get("model", "")), res["label"])
        ax_land.set_title(f"{model_title}: landscape", pad=5)
        ax_snr.set_title(f"{model_title}: SNR", pad=5)

        # Panel labels are placed just inside the axes to survive tight PDF crops.
        ax_land.text(
            0.01, 0.98, f"({panel_letters[2 * row]})",
            transform=ax_land.transAxes, ha="left", va="top",
            fontsize=9.2, fontweight="bold",
        )
        ax_snr.text(
            0.01, 0.98, f"({panel_letters[2 * row + 1]})",
            transform=ax_snr.transAxes, ha="left", va="top",
            fontsize=9.2, fontweight="bold",
        )

    # One legend for all eight panels.
    legend_keys = [key for key in METHOD_ORDER if any(
        key in res["curves"] for res in results_list
    )]
    legend_handles = [
        Line2D(
            [0], [0],
            color=PALETTE[key],
            marker=MARKERS[key],
            markersize=4.2,
            linewidth=1.5,
            markeredgewidth=0.5,
            label=DISPLAY_LABELS[key],
        )
        for key in legend_keys
    ]

    fig.legend(
        handles=legend_handles,
        labels=[DISPLAY_LABELS[key] for key in legend_keys],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.050),
        ncol=4,
        frameon=True,
        framealpha=1.0,
        edgecolor="0.82",
        columnspacing=1.25,
        handlelength=2.1,
        handletextpad=0.55,
    )
    fig.text(
        0.5,
        0.016,
        "SNR axes are scaled separately by model; compare methods within a panel, "
        "not absolute SNR levels across models.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        style="italic",
        color="0.30",
    )

    fig.subplots_adjust(
        left=0.095,
        right=0.985,
        top=0.985,
        bottom=0.125,
        hspace=0.48,
        wspace=0.31,
    )

    if savepath:
        base = Path(savepath)
        if base.suffix.lower() in {".pdf", ".png"}:
            base = base.with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)

        pdf_path = base.with_suffix(".pdf")
        png_path = base.with_suffix(".png")
        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"[saved] {pdf_path}")
        print(f"[saved] {png_path}")

        caption = (
            "Controlled identification landscapes and separation signal-to-noise "
            f"ratios at T={results_list[0]['T']}. Left panels show each discrepancy's "
            "mean distance after separate min--max normalisation over the parameter "
            "grid. Right panels show the mean separation from the true-parameter "
            "distance relative to simulation-side variation; shaded regions are "
            f"{int(round(confidence * 100))}% Monte Carlo intervals across observed "
            "datasets. Dashed vertical lines mark the data-generating parameter. "
            "SNR axes are model-specific and should be compared within, rather than "
            "across, panels."
        )
        caption_path = base.with_name(base.name + "_caption.txt")
        caption_path.write_text(caption + "\n")
        print(f"[saved] {caption_path}")

    return fig


def run_and_save(model_keys, T, saver=None, **kw):
    """Compute landscapes for several models at one T; optionally auto-save each.
    Skips any (model, T) combination already present in the saver's index, so an
    interrupted multi-T run can simply be restarted from the top."""
    n_grid = kw.get("n_grid", 21)
    D_obs = kw.get("D_obs", 30)
    M_sim = kw.get("M_sim", 100)

    results = []
    for mk in model_keys:
        if saver is not None and _already_saved(saver, mk, T, n_grid, D_obs, M_sim):
            print(f"[skip] {mk} T={T} already saved, skipping recompute")
            continue
        res = compute_landscape(mk, T, **kw)
        results.append(res)
        if saver is not None:
            # store grid + per-curve arrays (drop nothing); detailed filename
            payload = {"grid": res["grid"],
                       **{f"{k}__{q}": np.asarray(c[q])
                          for k, c in res["curves"].items()
                          for q in ("mean", "mean_norm", "snr", "snr_se")}}
            saver.save(payload, model=mk,
                       params={"theta0": res["theta0"], "T": T,
                               "param": res["param"], "D": res["D_obs"],
                               "M": res["M_sim"], "ngrid": res["grid"].size,
                               "disc": "ALL"},
                       meta={"experiment_kind": "snr_landscape"})
    return results


def _npz_matches_model_and_T(path, model_key, T):
    """Conservative filename check for ResultSaver landscape files."""
    name = path.name.upper()
    if f"T{int(T)}" not in name:
        return False
    if model_key == "GARCH" and "GJR" in name:
        return False
    tokens = {
        "AR1": ("AR1",),
        "BILINEAR": ("BILINEAR",),
        "GARCH": ("GARCH",),
        "GJR": ("GJR",),
    }[model_key]
    return any(token in name for token in tokens)


def _load_saved_landscape(result_dir, model_key, T):
    """Load the newest compatible saved landscape NPZ for one model and T.

    ResultSaver filenames have changed slightly across versions, so discovery is
    deliberately based on both filename tokens and the required NPZ keys.
    """
    from pathlib import Path

    result_dir = Path(result_dir)
    if not result_dir.exists():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    candidates = []
    for path in result_dir.rglob("*.npz"):
        if not _npz_matches_model_and_T(path, model_key, T):
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                keys = set(data.files)
                if "grid" not in keys:
                    continue
                if not any(key.endswith("__snr") for key in keys):
                    continue
            candidates.append(path)
        except (OSError, ValueError):
            continue

    if not candidates:
        raise FileNotFoundError(
            f"No saved SNR-landscape NPZ found for {model_key}, T={T}, "
            f"under {result_dir}."
        )

    path = max(candidates, key=lambda p: p.stat().st_mtime)
    model = MODELS[model_key]
    with np.load(path, allow_pickle=False) as data:
        grid = np.asarray(data["grid"])
        theta0 = float(model["theta0"])
        g0 = int(np.argmin(np.abs(grid - theta0)))
        curves = {}
        for key in METHOD_ORDER:
            required = [
                f"{key}__mean",
                f"{key}__mean_norm",
                f"{key}__snr",
                f"{key}__snr_se",
            ]
            if not all(name in data.files for name in required):
                continue
            curves[key] = {
                "label": DISPLAY_LABELS[key],
                "mean": np.asarray(data[f"{key}__mean"]),
                "mean_norm": np.asarray(data[f"{key}__mean_norm"]),
                "snr": np.asarray(data[f"{key}__snr"]),
                "snr_se": np.asarray(data[f"{key}__snr_se"]),
            }

    if not curves:
        raise ValueError(f"No compatible discrepancy curves were found in {path}.")

    print(f"[loaded] {model_key}, T={T}: {path.name}")
    return {
        "model": model_key,
        "T": int(T),
        "grid": grid,
        "theta0": theta0,
        "g0": g0,
        "param": model["param"],
        "label": model["label"],
        "D_obs": None,
        "M_sim": None,
        "curves": curves,
        "source_file": str(path),
    }


def load_saved_models(result_dir, model_keys, T):
    """Load all model landscapes needed for the combined thesis figure."""
    return [
        _load_saved_landscape(result_dir, model_key, T)
        for model_key in model_keys
    ]


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description=(
            "Create the thesis-ready controlled landscape/SNR figure from saved "
            "snr-landscape results. By default no simulation is rerun."
        )
    )
    parser.add_argument("--T", type=int, default=2000)
    parser.add_argument(
        "--result-dir",
        default="parallel_results",
        help="Folder containing the existing snr-landscape NPZ files.",
    )
    parser.add_argument(
        "--output",
        default=(
            "thesis_plot_options_gallery/01_controlled_models/"
            "controlled_01_landscape_snr_grid"
        ),
        help="Output path without extension. Both PDF and PNG are written.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help=(
            "Rerun the four landscape experiments before plotting. This is "
            "expensive and is not required when the NPZ files already exist."
        ),
    )
    parser.add_argument("--d-obs", type=int, default=30)
    parser.add_argument("--m-sim", type=int, default=100)
    parser.add_argument("--n-grid", type=int, default=21)
    parser.add_argument("--n-jobs", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20260616)
    args = parser.parse_args()

    model_keys = ["AR1", "BILINEAR", "GARCH", "GJR"]

    if args.recompute:
        from results_io import ResultSaver
        saver = ResultSaver(
            "snr-landscape",
            result_dir=args.result_dir,
            base_meta={"seed": args.seed},
        )
        newly_computed = run_and_save(
            model_keys,
            args.T,
            saver=saver,
            D_obs=args.d_obs,
            M_sim=args.m_sim,
            n_grid=args.n_grid,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )
        # run_and_save skips existing files, so reload all four models afterwards
        # to guarantee a complete 4x2 figure.
        del newly_computed

    results = load_saved_models(args.result_dir, model_keys, args.T)
    plot_models(results, savepath=args.output, confidence=0.95)
    print("\nDone. Use the PDF in Overleaf:")
    print(Path(args.output).with_suffix(".pdf"))


if __name__ == "__main__":
    main()
