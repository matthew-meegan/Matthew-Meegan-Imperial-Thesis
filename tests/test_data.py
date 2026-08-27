from pathlib import Path

import numpy as np
import pandas as pd

from abcgsv.data import prepare_return_data


def test_prepare_return_data(tmp_path: Path):
    dates = pd.date_range("2020-01-01", periods=800, freq="B")
    prices = 100.0 * np.exp(np.cumsum(np.linspace(-0.001, 0.001, len(dates))))
    csv = tmp_path / "x.csv"
    pd.DataFrame({"DATE": dates, "SP500": prices}).to_csv(csv, index=False)
    out = tmp_path / "r.npz"
    meta = tmp_path / "m.json"
    prepare_return_data(csv, out, meta, "SP500", "2020-01-01", "2025-01-01", 100, 100.0)
    with np.load(out, allow_pickle=False) as f:
        assert len(f["test"]) == 100
        assert abs(float(np.mean(f["train"]))) < 1e-12
        assert len(f["train_dates"]) == len(f["train"])
    assert meta.exists()
