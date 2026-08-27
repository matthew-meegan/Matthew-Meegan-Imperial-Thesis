#!/usr/bin/env python
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from abcgsv.models import PARAMETER_NAMES
from abcgsv.utils import atomic_save_npz, atomic_write_json, load_config, project_root


def split_rhat(chains: np.ndarray) -> np.ndarray:
    m, n, d = chains.shape
    n2 = n // 2
    split = np.concatenate([chains[:, :n2], chains[:, -n2:]], axis=0)
    m2 = split.shape[0]
    means = split.mean(axis=1)
    vars_ = split.var(axis=1, ddof=1)
    W = vars_.mean(axis=0)
    B = n2 * means.var(axis=0, ddof=1)
    var_hat = (n2 - 1) / n2 * W + B / n2
    return np.sqrt(var_hat / W)


def autocorrelation_1d(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    var = np.dot(x, x) / n
    out = np.ones(max_lag + 1)
    for lag in range(1, max_lag + 1):
        out[lag] = np.dot(x[:-lag], x[lag:]) / ((n - lag) * var)
    return out


def rough_ess(chains: np.ndarray) -> np.ndarray:
    m, n, d = chains.shape
    result = np.empty(d)
    for j in range(d):
        acfs = np.vstack([autocorrelation_1d(chains[c, :, j], min(n - 1, 1000)) for c in range(m)])
        rho = acfs.mean(axis=0)
        total = 0.0
        for k in range(1, len(rho) - 1, 2):
            pair = rho[k] + rho[k + 1]
            if pair < 0:
                break
            total += pair
        result[j] = m * n / max(1.0 + 2.0 * total, 1.0)
    return result


def main() -> None:
    cfg = load_config()
    pcfg = cfg["pmmh"]
    burn = int(pcfg["burn_in"])
    thin = int(pcfg["thin"])
    chains = []
    acceptance = []
    for c in range(int(pcfg["chains"])):
        path = project_root() / "results" / "pmmh" / f"chain_{c}" / "chain.npz"
        with np.load(path, allow_pickle=False) as f:
            if not bool(f["complete"]):
                raise RuntimeError(f"Incomplete chain {path}")
            chains.append(f["theta"][burn::thin])
            acceptance.append(float(f["accepted"].mean()))
    min_n = min(map(len, chains))
    arr = np.stack([c[:min_n] for c in chains])
    rhat = split_rhat(arr)
    ess = rough_ess(arr)
    pooled = arr.reshape(-1, arr.shape[-1])
    out = project_root() / "results" / "analysis" / "pmmh"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, name in enumerate(PARAMETER_NAMES):
        rows.append({
            "parameter": name,
            "mean": float(pooled[:, j].mean()),
            "sd": float(pooled[:, j].std(ddof=1)),
            "q05": float(np.quantile(pooled[:, j], 0.05)),
            "q50": float(np.quantile(pooled[:, j], 0.5)),
            "q95": float(np.quantile(pooled[:, j], 0.95)),
            "split_rhat": float(rhat[j]),
            "rough_ess": float(ess[j]),
        })
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    atomic_save_npz(out / "pooled_posterior.npz", theta=pooled)
    atomic_write_json(out / "diagnostics.json", {
        "acceptance_rates": acceptance,
        "draws_per_chain": min_n,
        "split_rhat": dict(zip(PARAMETER_NAMES, rhat.tolist())),
        "rough_ess": dict(zip(PARAMETER_NAMES, ess.tolist())),
    })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
