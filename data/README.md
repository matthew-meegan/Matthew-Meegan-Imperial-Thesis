# Real-data staging directory

The source archive deliberately does not redistribute the licensed S&P 500
index values or derived returns.

During `scripts/setup_and_submit.sh`, this directory is populated with:

- `SP500_FRED.csv` — optional user-supplied FRED-format source CSV;
- `sp500_returns.npz` — frozen train/test arrays used by every real-data job;
- `sp500_returns_metadata.json` — dates, transformations and SHA-256 hashes.

For a network-independent HPC setup, place `SP500_FRED.csv` here before running
the launcher. The expected CSV comes from the FRED `SP500` series and must have
a date column plus an `SP500` value column.
