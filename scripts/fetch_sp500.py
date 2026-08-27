#!/usr/bin/env python
from __future__ import annotations

import argparse

from abcgsv.data import download_fred_series, prepare_return_data
from abcgsv.utils import load_config, project_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-csv", default=None,
                        help="Use an existing FRED-format CSV instead of downloading")
    args = parser.parse_args()
    cfg = load_config(args.config)
    rcfg = cfg["real_data"]
    data_dir = project_root() / "data"
    csv_path = data_dir / "SP500_FRED.csv"
    if args.input_csv:
        csv_path = project_root() / args.input_csv if not str(args.input_csv).startswith("/") else args.input_csv
    else:
        print(f"Downloading official FRED series {rcfg['series_id']}...")
        download_fred_series(rcfg["series_id"], csv_path)
    prepare_return_data(
        input_csv=csv_path,
        output_npz=data_dir / "sp500_returns.npz",
        metadata_json=data_dir / "sp500_returns_metadata.json",
        series_id=rcfg["series_id"],
        start_date=rcfg["start_date"],
        end_date=rcfg["end_date"],
        holdout=int(rcfg["holdout"]),
        return_multiplier=float(rcfg["return_multiplier"]),
    )
    print(f"Prepared {data_dir / 'sp500_returns.npz'}")


if __name__ == "__main__":
    main()
