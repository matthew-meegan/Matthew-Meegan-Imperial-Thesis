from __future__ import annotations

from pathlib import Path
import hashlib
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .utils import atomic_save_npz, atomic_write_json, ensure_dir, sha256_array


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def download_fred_series(series_id: str, output_csv: str | Path) -> Path:
    output_csv = Path(output_csv)
    ensure_dir(output_csv.parent)
    url = FRED_CSV_URL.format(series_id=series_id)
    with urlopen(url, timeout=60) as response:
        content = response.read()
    output_csv.write_bytes(content)
    return output_csv


def prepare_return_data(
    input_csv: str | Path,
    output_npz: str | Path,
    metadata_json: str | Path,
    series_id: str,
    start_date: str,
    end_date: str,
    holdout: int,
    return_multiplier: float = 100.0,
) -> None:
    df = pd.read_csv(input_csv)
    date_candidates = [c for c in ("DATE", "date", "observation_date") if c in df.columns]
    if not date_candidates:
        raise ValueError(f"FRED CSV must contain a date column; found {list(df.columns)}")
    date_col = date_candidates[0]
    value_col = series_id if series_id in df.columns else df.columns[-1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[date_col, value_col]).sort_values(date_col)
    mask = (df[date_col] >= pd.Timestamp(start_date)) & (df[date_col] <= pd.Timestamp(end_date))
    df = df.loc[mask].copy()
    if len(df) < holdout + 500:
        raise ValueError(f"Only {len(df)} prices after filtering; need at least holdout+500")
    prices = df[value_col].to_numpy(float)
    dates = df[date_col].dt.strftime("%Y-%m-%d").to_numpy(str)
    returns = return_multiplier * np.diff(np.log(prices))
    return_dates = dates[1:]
    split = len(returns) - int(holdout)
    train_raw = returns[:split]
    train_mean = float(np.mean(train_raw))
    train = train_raw - train_mean
    test = returns[split:] - train_mean
    atomic_save_npz(
        output_npz,
        prices=prices,
        price_dates=dates,
        returns=returns,
        return_dates=return_dates,
        train=train,
        test=test,
        train_dates=return_dates[:split],
        test_dates=return_dates[split:],
        train_mean=np.asarray(train_mean),
        return_multiplier=np.asarray(return_multiplier),
    )
    source_path = Path(input_csv)
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    atomic_write_json(metadata_json, {
        "series_id": series_id,
        "source": "FRED",
        "source_csv": str(source_path),
        "source_csv_sha256": source_sha256,
        "train_array_sha256": sha256_array(train),
        "test_array_sha256": sha256_array(test),
        "start_date_requested": start_date,
        "end_date_requested": end_date,
        "first_price_date": str(dates[0]),
        "last_price_date": str(dates[-1]),
        "n_prices": int(len(prices)),
        "n_returns": int(len(returns)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_mean_percentage_points": train_mean,
        "return_multiplier": return_multiplier,
        "transformation": "multiplier * diff(log(price)); training mean removed from train and test",
    })
