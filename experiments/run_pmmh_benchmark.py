#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

import numpy as np

from abcgsv.pmmh import run_pmmh
from abcgsv.priors import prior_from_config
from abcgsv.utils import atomic_write_json, load_config, project_root, sha256_array, stable_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain", type=int, required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    pcfg = cfg["pmmh"]
    if not 0 <= args.chain < int(pcfg["chains"]):
        raise ValueError(args.chain)
    with np.load(project_root() / "data" / "sp500_returns.npz", allow_pickle=False) as f:
        train = f["train"]
    calibration_path = project_root() / "results" / "pmmh" / "pf_calibration.json"
    if calibration_path.exists():
        filter_particles = int(json.loads(calibration_path.read_text())["selected_filter_particles"])
    else:
        filter_particles = int(pcfg["filter_particles"])
    out = project_root() / "results" / "pmmh" / f"chain_{args.chain}"
    out.mkdir(parents=True, exist_ok=True)
    seed = stable_seed(pcfg["base_seed"], "pmmh", args.chain)
    run_spec = {
        "schema_version": 1,
        "chain": int(args.chain),
        "data_sha256": sha256_array(train),
        "seed": int(seed),
        "prior": cfg["prior"],
        "pmmh": pcfg,
        "selected_filter_particles": filter_particles,
    }
    spec_path = out / "run_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text()) != run_spec:
            raise RuntimeError(f"PMMH run specification mismatch in {out}")
    else:
        atomic_write_json(spec_path, run_spec)
    result = run_pmmh(
        y=train,
        prior=prior_from_config(cfg),
        iterations=int(pcfg["iterations"]),
        n_filter_particles=filter_particles,
        seed=seed,
        checkpoint_path=out / "chain.npz",
        adapt_start=int(pcfg["adapt_start"]),
        initial_theta=np.asarray(pcfg["initial_thetas"][args.chain], dtype=float),
        initial_proposal_sd=np.asarray(pcfg["initial_proposal_sd_z"], dtype=float),
    )
    burn = int(pcfg["burn_in"])
    thin = int(pcfg["thin"])
    post = result["theta"][burn::thin]
    atomic_write_json(out / "summary.json", {
        "chain": args.chain,
        "seed": int(seed),
        "iterations": int(pcfg["iterations"]),
        "burn_in": burn,
        "thin": thin,
        "filter_particles": filter_particles,
        "initial_theta": pcfg["initial_thetas"][args.chain],
        "initial_proposal_sd_z": pcfg["initial_proposal_sd_z"],
        "acceptance_rate": float(np.mean(result["accepted"])),
        "posterior_mean": np.mean(post, axis=0).tolist(),
        "posterior_sd": np.std(post, axis=0, ddof=1).tolist(),
        "posterior_q05": np.quantile(post, 0.05, axis=0).tolist(),
        "posterior_q95": np.quantile(post, 0.95, axis=0).tolist(),
    })
    print(f"Completed PMMH chain {args.chain}")


if __name__ == "__main__":
    main()
