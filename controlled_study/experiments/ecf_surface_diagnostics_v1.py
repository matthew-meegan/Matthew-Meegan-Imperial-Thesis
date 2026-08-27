from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from discrepancies import ecf_prepare_observed
from models import MODELS


MODEL_KEYS = ("AR1", "BILINEAR", "GARCH", "GJR")
LAGS = (1, 2, 3, 4, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=20260811)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    if not 0 <= args.index < len(MODEL_KEYS):
        raise ValueError(args.index)

    model_key = MODEL_KEYS[args.index]
    model = MODELS[model_key]
    theta0 = float(model["theta0"])
    simulate = model["simulate"]

    out = Path(args.output_root) / model_key
    out.mkdir(parents=True, exist_ok=True)

    all_sigma = None
    energies = np.empty((args.reps, len(LAGS)))
    antisymmetry_ratios = np.empty((args.reps, len(LAGS)))
    imaginary_ratios = np.empty((args.reps, len(LAGS)))

    u = None
    Wgrid = None

    for r in range(args.reps):
        # Deterministic, independent seed for every model/replicate.
        ss = np.random.SeedSequence(
            [args.base_seed, args.index, r]
        )
        rng = np.random.default_rng(ss)

        x = simulate(theta0, args.T, rng)

        prep = ecf_prepare_observed(
            x,
            lags=LAGS,
            grid_max=3.5,
            n_grid=15,
            weight_scale=1.0,
            standardize=True,
        )

        if u is None:
            u = np.asarray(prep["u"])
            Wgrid = np.asarray(prep["Wgrid"])

            all_sigma = np.empty(
                (
                    args.reps,
                    len(LAGS),
                    len(u),
                    len(u),
                ),
                dtype=np.complex128,
            )

        for li, lag in enumerate(LAGS):
            s = np.asarray(prep["sigma_obs"][lag])

            all_sigma[r, li] = s

            total_energy = float(
                np.sum(Wgrid * np.abs(s) ** 2)
            )

            antisymmetric = 0.5 * (s - s.T)

            anti_energy = float(
                np.sum(
                    Wgrid
                    * np.abs(antisymmetric) ** 2
                )
            )

            imag_energy = float(
                np.sum(
                    Wgrid
                    * np.imag(s) ** 2
                )
            )

            energies[r, li] = total_energy

            antisymmetry_ratios[r, li] = (
                anti_energy / total_energy
                if total_energy > 0
                else np.nan
            )

            imaginary_ratios[r, li] = (
                imag_energy / total_energy
                if total_energy > 0
                else np.nan
            )

    # Full raw complex surfaces are retained.
    np.savez_compressed(
        out / "ecf_surfaces.npz",
        sigma=all_sigma,
        u=u,
        lags=np.asarray(LAGS),
        energy=energies,
        antisymmetry_ratio=antisymmetry_ratios,
        imaginary_ratio=imaginary_ratios,
        mean_sigma=np.mean(all_sigma, axis=0),
        mean_abs_sigma=np.mean(
            np.abs(all_sigma), axis=0
        ),
        rms_abs_sigma=np.sqrt(
            np.mean(np.abs(all_sigma) ** 2, axis=0)
        ),
        theta0=np.asarray(theta0),
        T=np.asarray(args.T),
        reps=np.asarray(args.reps),
        base_seed=np.asarray(args.base_seed),
    )

    rows = []

    for li, lag in enumerate(LAGS):
        rows.append({
            "model": model_key,
            "lag": lag,
            "T": args.T,
            "reps": args.reps,
            "theta0": theta0,
            "mean_weighted_surface_energy":
                float(np.mean(energies[:, li])),
            "sd_weighted_surface_energy":
                float(np.std(energies[:, li], ddof=1)),
            "mean_antisymmetry_ratio":
                float(
                    np.mean(
                        antisymmetry_ratios[:, li]
                    )
                ),
            "mean_imaginary_energy_ratio":
                float(
                    np.mean(
                        imaginary_ratios[:, li]
                    )
                ),
        })

    with (out / "surface_summary.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "experiment": "ecf-surface-diagnostics-v1",
        "model": model_key,
        "truth": theta0,
        "T": args.T,
        "replicates": args.reps,
        "base_seed": args.base_seed,
        "lags": list(LAGS),
        "grid_min": -3.5,
        "grid_max": 3.5,
        "n_grid": 15,
        "argument_weight": "Gaussian exp(-u^2/2)",
        "standardize": True,
        "saved_object":
            "full complex empirical sigma_j surface "
            "for every replicate and lag",
    }

    with (out / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"ECF_SURFACE_COMPLETE model={model_key} "
        f"T={args.T} reps={args.reps}"
    )

    for row in rows:
        print(
            f"lag={row['lag']} "
            f"energy={row['mean_weighted_surface_energy']:.6g} "
            f"anti_ratio={row['mean_antisymmetry_ratio']:.6g} "
            f"imag_ratio={row['mean_imaginary_energy_ratio']:.6g}"
        )


if __name__ == "__main__":
    main()
