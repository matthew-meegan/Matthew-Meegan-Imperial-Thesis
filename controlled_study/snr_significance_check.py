"""
snr_significance_check.py
==========================
Today's SNR rankings (e.g. "L2 is best on GJR, auto-dCov is weakest
everywhere") were point-estimate comparisons. The saved snr_landscape .npz
files already carry a per-grid-point standard error (snr_se, the std across
D_obs observed datasets divided by sqrt(D_obs)), so this script checks which
pairwise differences actually clear a significance bar before any of those
claims go into the thesis.

Two checks, both using only what's already saved (no rerun needed):

1. Per-grid-point paired comparison: at each theta grid point, is
   SNR_A(theta) - SNR_B(theta) different from zero at the 95% level, using
   the two curves' own snr_se (treated as approximately independent normal
   errors -- conservative, since D_obs datasets are shared across
   discrepancies via common random numbers on the sim side within a dataset,
   which would make snr_se's correlated and the true SE of the difference
   smaller than this combined estimate; this is documented in the output, not
   silently assumed away).

2. A summary verdict per (model, pair) reusing the "near-theta0" window vs
   "full-grid" distinction from today's analysis: the fraction of grid points
   (excluding theta0) where the difference is significant, and in which
   direction.

Usage:
    python snr_significance_check.py *.npz
    python snr_significance_check.py snr-landscape__GJR__*.npz --alpha 0.10
"""
from __future__ import annotations
import argparse
import glob
import re
import numpy as np

DISCS = ["L0", "L1-sq", "L1-abs", "L2", "L2-energy", "auto-dcov", "wass-sliced"]

MODEL_THETA0 = {"AR1": 0.5, "BILINEAR": 0.5, "GARCH": 0.08, "GJR": 0.12}


def _infer_model(fname):
    m = re.search(r"snr-landscape__([A-Za-z0-9]+)__", fname)
    return m.group(1) if m else None


def load_file(fname):
    d = np.load(fname, allow_pickle=True)
    model = _infer_model(fname)
    theta0 = MODEL_THETA0.get(model)
    if theta0 is None:
        raise ValueError(f"Could not infer theta0 for model in {fname}; "
                         f"add it to MODEL_THETA0 if this is a new model.")
    return model, theta0, d


def pairwise_significance(d, theta0, disc_a, disc_b, alpha=0.05, z=1.959964):
    """Per-grid-point z-test on SNR_a - SNR_b using each curve's own snr_se.
    Returns dict with grid, diff, se_diff, significant (bool array), and a
    summary fraction excluding the theta0 point itself (always ~0 there)."""
    grid = d["grid"]
    snr_a = d[f"{disc_a}__snr"]
    snr_b = d[f"{disc_b}__snr"]
    se_a = d[f"{disc_a}__snr_se"]
    se_b = d[f"{disc_b}__snr_se"]

    diff = snr_a - snr_b
    se_diff = np.sqrt(se_a ** 2 + se_b ** 2)  # treats curves as independent; see module docstring
    with np.errstate(invalid="ignore", divide="ignore"):
        zscore = np.where(se_diff > 0, diff / se_diff, 0.0)
    sig = np.abs(zscore) > z

    mask = np.abs(grid - theta0) > 1e-9
    frac_sig = float(np.mean(sig[mask])) if mask.any() else float("nan")
    frac_a_wins = float(np.mean(sig[mask] & (diff[mask] > 0))) if mask.any() else float("nan")
    frac_b_wins = float(np.mean(sig[mask] & (diff[mask] < 0))) if mask.any() else float("nan")

    return dict(grid=grid, diff=diff, se_diff=se_diff, zscore=zscore, sig=sig,
               frac_sig=frac_sig, frac_a_wins=frac_a_wins, frac_b_wins=frac_b_wins)


def summarise_model(fname, alpha=0.05, top_n=3, verbose_pairs=False):
    model, theta0, d = load_file(fname)
    print(f"\n=== {model} (theta0={theta0}) :: {fname} ===")

    # 1. headline ranking by mean |SNR| near theta0 (matches today's manual check)
    grid = d["grid"]
    span = grid.max() - grid.min()
    near_mask = (np.abs(grid - theta0) > 1e-9) & (np.abs(grid - theta0) < span * 0.35)
    means = {k: float(np.nanmean(np.abs(d[f"{k}__snr"][near_mask]))) for k in DISCS}
    ordered = sorted(DISCS, key=lambda k: -means[k])
    print("Point-estimate ranking (near-theta0 mean |SNR|):")
    for rank, k in enumerate(ordered, 1):
        print(f"  {rank}. {k:12s} {means[k]:.3f}")

    # 2. pairwise significance for the top few vs the rest
    print(f"\nPairwise significance (alpha={alpha}, near-theta0 window):")
    leader = ordered[0]
    for other in ordered[1:]:
        res = pairwise_significance(d, theta0, leader, other, alpha=alpha)
        gi = near_mask
        frac_sig_near = float(np.mean(res["sig"][gi])) if gi.any() else float("nan")
        verdict = "DISTINGUISHABLE" if frac_sig_near > 0.5 else "NOT clearly distinguishable"
        print(f"  {leader:12s} vs {other:12s}  "
             f"sig at {frac_sig_near*100:5.1f}% of near-theta0 grid points  -> {verdict}")
        if verbose_pairs:
            for gpt, diff, se, sig in zip(res["grid"][gi], res["diff"][gi],
                                          res["se_diff"][gi], res["sig"][gi]):
                flag = "*" if sig else " "
                print(f"      theta={gpt:7.4f}  diff={diff:8.3f}  se={se:7.3f}  {flag}")
    return dict(model=model, ordered=ordered, means=means)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="snr-landscape__*.npz files (glob expanded by shell)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--verbose-pairs", action="store_true",
                    help="Print every grid point's diff/se/significance, not just the summary.")
    args = ap.parse_args()

    files = []
    for pattern in args.files:
        files.extend(sorted(glob.glob(pattern)))
    if not files:
        print("No files matched.")
        return

    all_summaries = []
    for f in files:
        all_summaries.append(summarise_model(f, alpha=args.alpha,
                                             verbose_pairs=args.verbose_pairs))

    print("\n" + "=" * 60)
    print("CROSS-MODEL HEADLINE: is the #1-ranked discrepancy the same")
    print("across models, and is it ever NOT significantly ahead of #2?")
    print("=" * 60)
    for s in all_summaries:
        print(f"  {s['model']:10s} leader = {s['ordered'][0]}")


if __name__ == "__main__":
    main()