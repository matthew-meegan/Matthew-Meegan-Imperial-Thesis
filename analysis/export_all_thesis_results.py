from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "thesis_results_full_export.txt"

METHODS = [
    "L0",
    "L1-sq",
    "L1-abs",
    "L2",
    "L2-energy",
    "auto-dcov",
    "wass-sliced",
]

PARAMS = ["pi", "phi", "sigma_eta"]


def header(f, title, char="="):
    f.write("\n" + char * 100 + "\n")
    f.write(title + "\n")
    f.write(char * 100 + "\n")


def subheader(f, title):
    f.write("\n" + "-" * 100 + "\n")
    f.write(title + "\n")
    f.write("-" * 100 + "\n")


def weighted_quantile(x, w, qs):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    qs = np.asarray(qs, float)

    order = np.argsort(x)
    x = x[order]
    w = w[order]
    w = w / w.sum()

    cdf = np.cumsum(w)
    return np.interp(qs, cdf, x)


def weighted_mean(x, w):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    return np.sum(x * w[:, None], axis=0)


def ess(w):
    w = np.asarray(w, float)
    w = w / w.sum()
    return 1.0 / np.sum(w ** 2)


def safe_scalar(x, default=np.nan):
    try:
        a = np.asarray(x)
        if a.size == 1:
            return float(a.reshape(-1)[0])
    except Exception:
        pass
    return default


def read_json(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def load_smc(path):
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)

            if "particles" not in keys or "weights" not in keys:
                return None

            particles = np.asarray(z["particles"], float)
            weights = np.asarray(z["weights"], float)
            weights /= weights.sum()

            mean = weighted_mean(particles, weights)
            q05 = np.array([
                weighted_quantile(particles[:, j], weights, [0.05])[0]
                for j in range(particles.shape[1])
            ])
            q50 = np.array([
                weighted_quantile(particles[:, j], weights, [0.50])[0]
                for j in range(particles.shape[1])
            ])
            q95 = np.array([
                weighted_quantile(particles[:, j], weights, [0.95])[0]
                for j in range(particles.shape[1])
            ])

            out = {
                "mean": mean,
                "q05": q05,
                "q50": q50,
                "q95": q95,
                "ess": ess(weights),
                "n": len(weights),
            }

            for k in (
                "epsilon",
                "acceptance_rate",
                "complete",
                "population",
                "n_populations",
            ):
                if k in keys:
                    out[k] = z[k].copy()

            return out
    except Exception as e:
        return {"error": repr(e)}


def fmt_vec(x):
    return "[" + ", ".join(f"{float(v):.6f}" for v in np.asarray(x).reshape(-1)) + "]"


def describe(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]

    if not len(x):
        return "n=0"

    return (
        f"n={len(x)}, "
        f"mean={np.mean(x):.6g}, "
        f"sd={np.std(x, ddof=1) if len(x) > 1 else 0:.6g}, "
        f"median={np.median(x):.6g}, "
        f"min={np.min(x):.6g}, "
        f"max={np.max(x):.6g}"
    )


def dump_json_tree(f, root, filename):
    paths = sorted(root.rglob(filename))
    f.write(f"Found {len(paths)} files named {filename}\n")

    for p in paths:
        f.write(f"\nFILE: {p.relative_to(ROOT)}\n")
        obj = read_json(p)
        if obj is None:
            f.write("[Could not parse JSON]\n")
        else:
            f.write(json.dumps(obj, indent=2, default=str))
            f.write("\n")


def dump_csv(f, p):
    if not p.exists():
        f.write(f"MISSING: {p.relative_to(ROOT)}\n")
        return

    f.write(f"FILE: {p.relative_to(ROOT)}\n")
    f.write(p.read_text(errors="replace"))
    if not p.read_text(errors="replace").endswith("\n"):
        f.write("\n")


with OUT.open("w") as f:
    header(f, "ABC THESIS — COMPLETE COMPUTATIONAL RESULTS EXPORT")

    f.write(f"Project root: {ROOT}\n")
    f.write(f"Results root: {RESULTS}\n")

    # ------------------------------------------------------------------
    # COMPLETION COUNTS
    # ------------------------------------------------------------------
    header(f, "1. COMPLETION AUDIT")

    checks = [
        ("Repeated GSV recovery", RESULTS / "gsv_sim", "smc_result.npz", 350),
        ("S&P real-data fits", RESULTS / "gsv_real", "smc_result.npz", 21),
        (
            "Wasserstein embedding sensitivity",
            RESULTS / "wasserstein_embedding_sensitivity",
            "smc_result.npz",
            6,
        ),
        ("Lag sensitivity", RESULTS / "lag_sensitivity", "smc_result.npz", 12),
        (
            "Controlled epsilon/overlap",
            RESULTS / "controlled_diagnostics_v1",
            "raw_common_proposals_and_distances.npz",
            2,
        ),
        (
            "Equal-time",
            RESULTS / "fixed_time_v1",
            "fixed_time_result.npz",
            700,
        ),
        (
            "ECF surfaces",
            RESULTS / "ecf_surface_diagnostics_v1",
            "ecf_surfaces.npz",
            4,
        ),
        (
            "L2 vs Integrated GJR",
            RESULTS / "l2_vs_integrated_gjr_v1",
            "focused_l2_integrated_result.npz",
            50,
        ),
        (
            "Predictive",
            RESULTS / "gsv_predictive",
            "predictive_summary.json",
            7,
        ),
        (
            "Omitted leverage SMC",
            RESULTS / "gsv_omitted_leverage",
            "smc_result.npz",
            70,
        ),
        (
            "Omitted leverage diagnostics",
            RESULTS / "gsv_omitted_leverage",
            "misspec_diagnostics.npz",
            70,
        ),
    ]

    for name, root, pattern, target in checks:
        n = len(list(root.rglob(pattern))) if root.exists() else 0
        f.write(f"{name:40s}: {n:4d}/{target}\n")

    pf = RESULTS / "pmmh" / "pf_calibration.json"
    f.write(f"{'PF calibration':40s}: {int(pf.exists())}/1\n")

    pmmh_n = len(list((RESULTS / "pmmh").glob("chain_*/chain.npz")))
    f.write(f"{'PMMH chains':40s}: {pmmh_n}/4\n")

    # ------------------------------------------------------------------
    # REPEATED GSV RECOVERY
    # ------------------------------------------------------------------
    header(f, "2. REPEATED GSV RECOVERY — 50 DATASETS × 7 METHODS")

    truth = np.array([0.1850340372, 0.9, 0.363])

    for method in METHODS:
        subheader(f, method)

        paths = sorted(
            (RESULTS / "gsv_sim" / method).glob("dataset_*/smc_result.npz")
        )

        means = []
        widths = []
        covers = []
        errors = []
        esses = []

        for p in paths:
            r = load_smc(p)

            if r is None or "error" in r:
                f.write(f"{p}: ERROR {r}\n")
                continue

            means.append(r["mean"])
            widths.append(r["q95"] - r["q05"])
            covers.append(
                (truth >= r["q05"]) & (truth <= r["q95"])
            )
            errors.append(r["mean"] - truth)
            esses.append(r["ess"])

        if not means:
            f.write("No readable results.\n")
            continue

        means = np.vstack(means)
        widths = np.vstack(widths)
        covers = np.vstack(covers)
        errors = np.vstack(errors)

        for j, par in enumerate(PARAMS):
            rmse = np.sqrt(np.mean(errors[:, j] ** 2))
            bias = np.mean(errors[:, j])

            f.write(
                f"{par:10s}: "
                f"mean posterior mean={np.mean(means[:, j]):.6f}, "
                f"bias={bias:.6f}, "
                f"RMSE={rmse:.6f}, "
                f"mean 90% width={np.mean(widths[:, j]):.6f}, "
                f"coverage={np.mean(covers[:, j]):.3f}\n"
            )

        f.write(f"ESS: {describe(esses)}\n")

    # ------------------------------------------------------------------
    # S&P SEED STABILITY
    # ------------------------------------------------------------------
    header(f, "3. S&P 500 GSV — THREE SMC SEEDS PER METHOD")

    for method in METHODS:
        subheader(f, method)

        means = []

        for s in range(3):
            p = RESULTS / "gsv_real" / method / f"seed_{s}" / "smc_result.npz"
            r = load_smc(p)

            if r is None:
                f.write(f"seed {s}: MISSING/UNREADABLE\n")
                continue

            if "error" in r:
                f.write(f"seed {s}: ERROR {r['error']}\n")
                continue

            means.append(r["mean"])

            f.write(
                f"seed {s}: mean={fmt_vec(r['mean'])}; "
                f"median={fmt_vec(r['q50'])}; "
                f"90% CI low={fmt_vec(r['q05'])}; "
                f"high={fmt_vec(r['q95'])}; "
                f"ESS={r['ess']:.2f}\n"
            )

        if len(means) > 1:
            means = np.vstack(means)
            f.write(
                "Across-seed SD of posterior mean: "
                f"{fmt_vec(np.std(means, axis=0, ddof=1))}\n"
            )
            f.write(
                "Across-seed range of posterior mean: "
                f"{fmt_vec(np.ptp(means, axis=0))}\n"
            )

    # ------------------------------------------------------------------
    # WASSERSTEIN SENSITIVITY
    # ------------------------------------------------------------------
    header(f, "4. WASSERSTEIN EMBEDDING-DIMENSION SENSITIVITY")

    for k in (2, 5):
        subheader(f, f"k = {k}")

        for s in range(3):
            p = (
                RESULTS
                / "wasserstein_embedding_sensitivity"
                / f"k_{k}"
                / f"seed_{s}"
                / "smc_result.npz"
            )

            r = load_smc(p)

            if r and "error" not in r:
                f.write(
                    f"seed {s}: mean={fmt_vec(r['mean'])}; "
                    f"90%=[{fmt_vec(r['q05'])}, {fmt_vec(r['q95'])}]; "
                    f"ESS={r['ess']:.2f}\n"
                )
            else:
                f.write(f"seed {s}: MISSING/ERROR\n")

    f.write("\nBaseline k=3 is contained in Section 3 under wass-sliced.\n")

    # ------------------------------------------------------------------
    # LAG SENSITIVITY
    # ------------------------------------------------------------------
    header(f, "5. LEVEL-2 LAG-CUTOFF SENSITIVITY")

    lagroot = RESULTS / "lag_sensitivity"

    if lagroot.exists():
        for p in sorted(lagroot.rglob("smc_result.npz")):
            rel = p.relative_to(lagroot)
            r = load_smc(p)

            if r and "error" not in r:
                f.write(
                    f"{rel}: mean={fmt_vec(r['mean'])}; "
                    f"90% low={fmt_vec(r['q05'])}; "
                    f"high={fmt_vec(r['q95'])}; "
                    f"ESS={r['ess']:.2f}\n"
                )

    f.write(
        "\nBaseline L=5 results are in the main simulated/real fits and "
        "should be compared against L=2,10,20 above.\n"
    )

    # ------------------------------------------------------------------
    # EPSILON SENSITIVITY + OVERLAP
    # ------------------------------------------------------------------
    header(f, "6. EPSILON / ACCEPTANCE-FRACTION SENSITIVITY")

    diagroot = RESULTS / "controlled_diagnostics_v1"

    for model in ("BILINEAR", "GARCH"):
        subheader(f, model)
        dump_csv(f, diagroot / model / "epsilon_summary.csv")

    header(f, "7. ACCEPTED-SET OVERLAP / JACCARD")

    for model in ("BILINEAR", "GARCH"):
        subheader(f, model)

        p = diagroot / model / "jaccard_q002_replicates.csv"

        if not p.exists():
            f.write("Missing Jaccard replicate file.\n")
            continue

        rows = list(csv.DictReader(p.open()))
        grouped = defaultdict(list)

        for r in rows:
            grouped[(r["method_a"], r["method_b"])].append(
                float(r["jaccard"])
            )

        for pair, vals in sorted(grouped.items()):
            f.write(
                f"{pair[0]:12s} vs {pair[1]:12s}: "
                f"{describe(vals)}\n"
            )

    # ------------------------------------------------------------------
    # EQUAL WALL CLOCK
    # ------------------------------------------------------------------
    header(f, "8. EQUAL 20-MINUTE WALL-CLOCK ABC COMPARISON")

    fixedroot = RESULTS / "fixed_time_v1"

    for model in ("BILINEAR", "GARCH"):
        subheader(f, model)

        truth_model = 0.5 if model == "BILINEAR" else 0.08

        for method in METHODS:
            metas = sorted(
                (fixedroot / model / method).glob("dataset_*/metadata.json")
            )

            rows = [
                read_json(p) for p in metas
            ]
            rows = [r for r in rows if r is not None]

            if not rows:
                f.write(f"{method:12s}: no results\n")
                continue

            post = np.array([r["posterior_mean"] for r in rows], float)
            widths = np.array([r["ci_width"] for r in rows], float)
            cover = np.array([r["covers_truth"] for r in rows], float)
            nprop = np.array([r["n_proposals"] for r in rows], float)
            qeff = np.array(
                [r["effective_acceptance_fraction"] for r in rows],
                float,
            )
            elapsed = np.array(
                [r["actual_proposal_seconds"] for r in rows],
                float,
            )

            rmse = np.sqrt(np.mean((post - truth_model) ** 2))
            bias = np.mean(post - truth_model)

            f.write(
                f"{method:12s}: "
                f"bias={bias:.6f}, RMSE={rmse:.6f}, "
                f"mean width={np.mean(widths):.6f}, "
                f"coverage={np.mean(cover):.3f}, "
                f"mean proposals={np.mean(nprop):.1f}, "
                f"median proposals={np.median(nprop):.1f}, "
                f"mean effective q={np.mean(qeff):.6f}, "
                f"mean elapsed={np.mean(elapsed):.2f}s\n"
            )

    # ------------------------------------------------------------------
    # ECF SURFACES
    # ------------------------------------------------------------------
    header(f, "9. ECF SURFACE DIAGNOSTICS")

    surfroot = RESULTS / "ecf_surface_diagnostics_v1"

    for model in ("AR1", "BILINEAR", "GARCH", "GJR"):
        subheader(f, model)
        dump_csv(f, surfroot / model / "surface_summary.csv")

    # ------------------------------------------------------------------
    # FOCUSED L2 VS INTEGRATED
    # ------------------------------------------------------------------
    header(f, "10. FULL LEVEL 2 VS INTEGRATED ECF — GJR")

    gjrroot = RESULTS / "l2_vs_integrated_gjr_v1"

    metas = sorted(gjrroot.glob("dataset_*/metadata.json"))
    rows = [read_json(p) for p in metas]
    rows = [r for r in rows if r]

    if rows:
        for name, key in (
            ("Full L2", "L2"),
            ("Integrated ECF", "Integrated_ECF_profile"),
        ):
            means = np.array([r[key]["mean"] for r in rows], float)
            truth_gjr = float(rows[0]["truth"])
            widths = np.array([r[key]["ci_width"] for r in rows], float)
            covers = np.array([r[key]["covers_truth"] for r in rows], float)

            f.write(
                f"{name}: "
                f"bias={np.mean(means-truth_gjr):.6f}, "
                f"RMSE={np.sqrt(np.mean((means-truth_gjr)**2)):.6f}, "
                f"mean width={np.mean(widths):.6f}, "
                f"coverage={np.mean(covers):.3f}\n"
            )

        j = np.array([r["accepted_set_jaccard"] for r in rows], float)
        rho = np.array([r["distance_spearman_rho"] for r in rows], float)

        f.write(f"Accepted-set Jaccard: {describe(j)}\n")
        f.write(f"Distance Spearman rho: {describe(rho)}\n")

    # ------------------------------------------------------------------
    # PREDICTIVE
    # ------------------------------------------------------------------
    header(f, "11. S&P POSTERIOR-PREDICTIVE / HOLDOUT RESULTS")

    predroot = RESULTS / "gsv_predictive"

    for method in METHODS:
        p = predroot / method / "predictive_summary.json"
        subheader(f, method)

        obj = read_json(p)

        if obj is None:
            f.write("MISSING\n")
        else:
            f.write(json.dumps(obj, indent=2, default=str))
            f.write("\n")

    # ------------------------------------------------------------------
    # OMITTED LEVERAGE
    # ------------------------------------------------------------------
    header(f, "12. OMITTED-LEVERAGE / MISSPECIFICATION EXPERIMENT")

    levroot = RESULTS / "gsv_omitted_leverage"

    for method in METHODS:
        subheader(f, method)

        metas = sorted(
            (levroot / method).glob("dataset_*/misspec_summary.json")
        )

        rows = [read_json(p) for p in metas]
        rows = [r for r in rows if r]

        if not rows:
            f.write("No readable summaries.\n")
            continue

        post = np.array([r["posterior_mean"] for r in rows], float)
        ref = np.array(rows[0]["generating_theta"], float)
        disp = post - ref

        f.write(
            "Mean pseudo-posterior location: "
            f"{fmt_vec(np.mean(post, axis=0))}\n"
        )

        f.write(
            "Mean displacement from generating theta: "
            f"{fmt_vec(np.mean(disp, axis=0))}\n"
        )

        for j, par in enumerate(PARAMS):
            f.write(
                f"{par} displacement: {describe(disp[:, j])}\n"
            )

        obslev = np.array(
            [r["observed_leverage"] for r in rows],
            float,
        )

        pct = np.array(
            [r["ppc_leverage_percentile"] for r in rows],
            float,
        )

        lags = rows[0]["leverage_lags"]

        for j, lag in enumerate(lags):
            f.write(
                f"lag {lag}: observed leverage {describe(obslev[:, j])}; "
                f"PPC percentile {describe(pct[:, j])}; "
                f"outside central 90% PPC="
                f"{np.mean((pct[:, j] < .05) | (pct[:, j] > .95)):.3f}\n"
            )

    # ------------------------------------------------------------------
    # PF CALIBRATION
    # ------------------------------------------------------------------
    header(f, "13. PARTICLE-FILTER CALIBRATION")

    if pf.exists():
        f.write(pf.read_text())
        f.write("\n")
    else:
        f.write("MISSING\n")

    # ------------------------------------------------------------------
    # PMMH
    # ------------------------------------------------------------------
    header(f, "14. PMMH BENCHMARK — FOUR CHAINS")

    pmmhroot = RESULTS / "pmmh"

    chains = []

    for i in range(4):
        p = pmmhroot / f"chain_{i}" / "chain.npz"

        if not p.exists():
            f.write(f"chain {i}: MISSING\n")
            continue

        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)

            theta = np.asarray(z["theta"], float)
            loglik = np.asarray(z["loglik"], float)
            accepted = np.asarray(z["accepted"], float)

            complete = (
                bool(np.asarray(z["complete"]).item())
                if "complete" in keys else False
            )

        f.write(
            f"chain {i}: iterations={len(theta)}, "
            f"complete={complete}, "
            f"acceptance={np.mean(accepted):.4f}, "
            f"loglik final={loglik[-1]:.4f}, "
            f"loglik max={np.max(loglik):.4f}\n"
        )

        # Frozen design: burn first 4000, thin by 2.
        kept = theta[4000::2]
        chains.append(kept)

        for j, par in enumerate(PARAMS):
            q = np.quantile(kept[:, j], [0.05, 0.5, 0.95])
            f.write(
                f"    {par}: "
                f"mean={np.mean(kept[:, j]):.6f}, "
                f"sd={np.std(kept[:, j], ddof=1):.6f}, "
                f"q05={q[0]:.6f}, median={q[1]:.6f}, q95={q[2]:.6f}\n"
            )

    if len(chains) == 4:
        arr = np.stack(chains, axis=0)

        # Split-free classic Gelman-Rubin R-hat.
        m, n, p = arr.shape

        f.write("\nCombined PMMH diagnostics:\n")

        for j, par in enumerate(PARAMS):
            x = arr[:, :, j]

            chain_means = np.mean(x, axis=1)
            chain_vars = np.var(x, axis=1, ddof=1)

            B = n * np.var(chain_means, ddof=1)
            W = np.mean(chain_vars)

            var_hat = ((n - 1) / n) * W + B / n
            rhat = math.sqrt(var_hat / W)

            pooled = x.reshape(-1)
            q = np.quantile(pooled, [0.05, 0.5, 0.95])

            f.write(
                f"{par}: pooled mean={np.mean(pooled):.6f}, "
                f"sd={np.std(pooled, ddof=1):.6f}, "
                f"q05={q[0]:.6f}, median={q[1]:.6f}, "
                f"q95={q[2]:.6f}, Rhat={rhat:.5f}\n"
            )

    # ------------------------------------------------------------------
    # ALL SMALL SUMMARY JSON/CSV FILES
    # ------------------------------------------------------------------
    header(f, "15. RAW SMALL SUMMARY FILES — FOR CROSS-CHECKING")

    useful_json_names = [
        "predictive_summary.json",
        "misspec_summary.json",
        "pf_calibration.json",
    ]

    for name in useful_json_names:
        subheader(f, f"All {name}")
        dump_json_tree(f, RESULTS, name)

    header(f, "END OF EXPORT")

print(f"WROTE: {OUT}")
print(f"SIZE: {OUT.stat().st_size / 1024:.1f} KiB")
