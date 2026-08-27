#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
ARCHIVE="abc_gsv_results_${STAMP}.tar.gz"
ITEMS=(results configs logs pbs environment.yml requirements.txt pyproject.toml README.md RUNBOOK.md EXPERIMENT_DESIGN.md submitted_jobs.txt)
[[ -f environment_explicit.txt ]] && ITEMS+=(environment_explicit.txt)
[[ -f pip_freeze.txt ]] && ITEMS+=(pip_freeze.txt)
[[ -f data/sp500_returns_metadata.json ]] && ITEMS+=(data/sp500_returns_metadata.json)
[[ -f data/sp500_returns.npz ]] && ITEMS+=(data/sp500_returns.npz)
[[ -d inputs ]] && ITEMS+=(inputs)
tar -czf "$ARCHIVE" "${ITEMS[@]}"
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"
echo "$ARCHIVE"
