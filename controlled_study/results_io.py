"""
results_io.py
=============
Automatic, self-documenting saving of experiment results for the ABC discrepancy
thesis. Every saved artefact carries the experiment, the model, and the full
parameter set IN ITS FILENAME, plus a sidecar JSON manifest recording complete
provenance (timestamp, seed, code hash of discrepancies.py, library versions,
and arbitrary user metadata). A single append-only index (results_index.jsonl)
lists every run so results are discoverable without opening files.

Filename schema
---------------
    {experiment}__{model}__{param-slug}__{timestamp}.{ext}
e.g.
    crossover-snr__GARCH__alpha0.08_beta0.85_T2000_disc-L2_seed20260616__20260624T142233Z.pkl

Design goals
------------
* No information loss: the filename is human-readable AND machine-parseable
  (split on "__", then on "_"); the JSON manifest is the authoritative record.
* No silent overwrite: a short content-independent counter is appended if a name
  collides within the same second.
* Light dependencies: numpy + stdlib always; pandas only if a DataFrame is saved.

Typical use (in a notebook / job)
---------------------------------
    from results_io import ResultSaver
    saver = ResultSaver("crossover-snr", result_dir="parallel_results",
                        base_meta={"seed": SEED, "n_abc": COV_N_ABC})

    path = saver.save(
        snr_dataframe,                       # DataFrame / dict / ndarray / any picklable
        model="GARCH",
        params={"alpha": 0.08, "beta": 0.85, "T": 2000,
                "disc": "L2", "lags": (1, 2, 3, 4, 5)},
        meta={"note": "phase-A confirm"},    # optional extra provenance
    )
"""
from __future__ import annotations

import json
import pickle
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone

import numpy as np


# ----------------------------------------------------------------------
# Filename construction
# ----------------------------------------------------------------------
def _fmt_value(v):
    """Compact, filename-safe rendering of a single parameter value."""
    if isinstance(v, float):
        # short but lossless-ish: strip trailing zeros, keep up to 6 sig figs
        s = f"{v:.6g}"
    elif isinstance(v, (list, tuple)):
        s = "-".join(_fmt_value(x) for x in v)
    elif isinstance(v, bool):
        s = "T" if v else "F"
    else:
        s = str(v)
    # sanitise: keep alnum, dot, minus, plus; replace the rest with nothing/dash
    out = []
    for ch in s:
        if ch.isalnum() or ch in ".+-":
            out.append(ch)
        elif ch in " /\\":
            out.append("-")
        # else drop
    return "".join(out)


def param_slug(params: dict) -> str:
    """Deterministic key-value slug, e.g. {'b':0.5,'T':2000} -> 'b0.5_T2000'."""
    if not params:
        return "noparams"
    parts = []
    for key in sorted(params):
        k = _fmt_value(key)
        v = _fmt_value(params[key])
        parts.append(f"{k}{v}" if v != "" else k)
    return "_".join(parts)


def _slug(text: str) -> str:
    return _fmt_value(str(text)).replace(".", "-") or "x"


def build_filename(experiment, model, params, ext, timestamp=None):
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{_slug(experiment)}__{_slug(model)}__{param_slug(params)}__{ts}"
    return f"{name}.{ext.lstrip('.')}", ts


# ----------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------
def _file_hash(path: Path, n=12):
    try:
        h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return h[:n]
    except Exception:
        return None


def _code_provenance():
    """Hash discrepancies.py (if alongside) so every result is tied to the code that made it."""
    here = Path(__file__).resolve().parent
    disc = here / "discrepancies.py"
    return {
        "discrepancies_sha256_12": _file_hash(disc),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


# ----------------------------------------------------------------------
# Saving / loading
# ----------------------------------------------------------------------
def _with_ext(base: Path, ext: str) -> Path:
    """Append an extension to the FULL name (param values contain dots, so
    Path.with_suffix would corrupt them)."""
    return base.parent / (base.name + "." + ext.lstrip("."))


def _save_payload(obj, base: Path):
    """Pick a format from the object type; return (path_written, kind)."""
    # pandas DataFrame -> parquet if possible, else csv; always picklable fallback
    try:
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            try:
                p = _with_ext(base, "parquet")
                obj.to_parquet(p)
                return p, "dataframe.parquet"
            except Exception:
                p = _with_ext(base, "csv")
                obj.to_csv(p, index=False)
                return p, "dataframe.csv"
    except ImportError:
        pass
    if isinstance(obj, np.ndarray):
        p = _with_ext(base, "npy")
        np.save(p, obj)
        return p, "ndarray.npy"
    if isinstance(obj, dict) and all(isinstance(v, np.ndarray) for v in obj.values()) and obj:
        p = _with_ext(base, "npz")
        np.savez_compressed(p, **obj)
        return p, "dict-of-arrays.npz"
    p = _with_ext(base, "pkl")
    with open(p, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return p, "pickle.pkl"


class ResultSaver:
    """
    Bound to one experiment and output folder; call .save(...) per result.
    Writes the data file, a sidecar .json manifest, and appends a line to
    results_index.jsonl in the same folder.
    """

    def __init__(self, experiment: str, result_dir="parallel_results",
                 base_meta: dict | None = None):
        self.experiment = experiment
        self.result_dir = Path(result_dir)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.base_meta = dict(base_meta or {})
        self.index_path = self.result_dir / "results_index.jsonl"

    def save(self, obj, model: str, params: dict,
             meta: dict | None = None, ext: str | None = None) -> Path:
        fname, ts = build_filename(self.experiment, model, params, ext or "pkl")
        base = self.result_dir / Path(fname).stem
        # collision guard within the same second
        suffix = 0
        while any(self.result_dir.glob(base.name + ".*")):
            suffix += 1
            base = self.result_dir / (Path(fname).stem + f"-{suffix}")

        data_path, kind = _save_payload(obj, base)

        manifest = {
            "experiment": self.experiment,
            "model": model,
            "params": _jsonable(params),
            "timestamp_utc": ts,
            "data_file": data_path.name,
            "data_kind": kind,
            "meta": _jsonable({**self.base_meta, **(meta or {})}),
            "provenance": _code_provenance(),
        }
        man_path = _with_ext(base, "json")
        man_path.write_text(json.dumps(manifest, indent=2))

        with open(self.index_path, "a") as fh:
            fh.write(json.dumps({**manifest, "manifest_file": man_path.name}) + "\n")

        print(f"[saved] {data_path.name}")
        return data_path


def _jsonable(obj):
    """Best-effort conversion of params/meta to JSON-serialisable form."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def load_result(path):
    """Load a saved payload by its data-file path (any of the supported formats)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pkl":
        with open(path, "rb") as fh:
            return pickle.load(fh)
    if ext == ".npy":
        return np.load(path, allow_pickle=True)
    if ext == ".npz":
        return dict(np.load(path, allow_pickle=True))
    if ext == ".parquet":
        import pandas as pd
        return pd.read_parquet(path)
    if ext == ".csv":
        import pandas as pd
        return pd.read_csv(path)
    raise ValueError(f"Unknown result extension: {ext}")


def load_index(result_dir="parallel_results"):
    """Return the run index as a DataFrame (or list of dicts if pandas absent)."""
    p = Path(result_dir) / "results_index.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    try:
        import pandas as pd
        return pd.json_normalize(rows)
    except ImportError:
        return rows


if __name__ == "__main__":
    saver = ResultSaver("selftest-experiment", result_dir="/tmp/ri_demo",
                        base_meta={"seed": 20260616})
    import numpy as _np
    p1 = saver.save({"a": _np.arange(5), "b": _np.ones(3)},
                    model="GARCH",
                    params={"alpha": 0.08, "beta": 0.85, "T": 2000, "disc": "L2"},
                    meta={"note": "demo dict-of-arrays"})
    p2 = saver.save(_np.linspace(0, 1, 10),
                    model="BILINEAR",
                    params={"b": 0.5, "T": 1000, "disc": "auto-dcov",
                            "lags": (1, 2, 3, 4, 5)})
    print("files:", sorted(x.name for x in Path("/tmp/ri_demo").iterdir()))
    print("reload p1:", {k: v.tolist() for k, v in load_result(p1).items()})
    idx = load_index("/tmp/ri_demo")
    cols = [c for c in ["experiment", "model", "data_file"] if c in getattr(idx, "columns", [])]
    print(idx[cols].to_string(index=False) if cols else idx)