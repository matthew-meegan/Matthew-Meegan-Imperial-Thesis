from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def pin_numeric_threads(n: int = 1) -> None:
    """Prevent BLAS oversubscription inside joblib/PBS workers."""
    for name in THREAD_ENV_VARS:
        os.environ.setdefault(name, str(n))


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else project_root() / "configs" / "main.json"
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stable_seed(*parts: Any, modulo: int = 2**32 - 1) -> int:
    """Stable seed independent of Python's salted hash."""
    payload = "|".join(map(str, parts)).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") % modulo



def sha256_array(values: np.ndarray) -> str:
    """Content hash including dtype and shape for reproducibility guards."""
    a = np.ascontiguousarray(np.asarray(values))
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("utf-8"))
    h.update(str(tuple(a.shape)).encode("utf-8"))
    h.update(a.view(np.uint8))
    return h.hexdigest()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def atomic_save_npz(path: str | Path, **arrays: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".json", mode="w", encoding="utf-8", delete=False
    ) as tmp:
        json.dump(payload, tmp, indent=2, sort_keys=True, default=json_default)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    try:
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def weighted_quantile(values: np.ndarray, quantiles: float | np.ndarray,
                      weights: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    q = np.atleast_1d(np.asarray(quantiles, dtype=float))
    if np.any((q < 0) | (q > 1)):
        raise ValueError("quantiles must lie in [0, 1]")
    if weights is None:
        result = np.quantile(values, q)
    else:
        weights = np.asarray(weights, dtype=float)
        if values.ndim != 1 or weights.ndim != 1 or len(values) != len(weights):
            raise ValueError("weighted_quantile expects matching one-dimensional arrays")
        order = np.argsort(values)
        v = values[order]
        w = np.maximum(weights[order], 0.0)
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("weights must have a positive finite sum")
        cdf = (np.cumsum(w) - 0.5 * w) / total
        result = np.interp(q, cdf, v, left=v[0], right=v[-1])
    return result if np.ndim(quantiles) else result[0]


def effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return float(1.0 / np.sum(w * w))


def systematic_resample(weights: np.ndarray, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    n_out = len(w) if n is None else int(n)
    positions = (rng.random() + np.arange(n_out)) / n_out
    return np.searchsorted(np.cumsum(w), positions, side="right")


def autocorrelation(x: np.ndarray, lags: list[int] | tuple[int, ...]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    denom = np.dot(x, x)
    if denom <= 0:
        return np.full(len(lags), np.nan)
    return np.asarray([np.dot(x[j:], x[:-j]) / denom for j in lags], dtype=float)
