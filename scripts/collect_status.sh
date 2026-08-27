#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Queue ==="
qstat -u "${USER}" || true

echo
echo_count() {
  printf "%-24s" "$1"
  if [[ -d "$2" ]]; then find "$2" -name "$3" | wc -l; else echo 0; fi
}
echo "=== Gate status ==="
printf "%-24s" "Pilot gate:"
grep -q "PILOT_GATE_PASSED" logs/gsv_pilot_*.log 2>/dev/null && echo PASSED || echo "not yet passed"
printf "%-24s" "Simulation sentinels:"
grep -l "SIMULATION_SENTINEL_PASSED" logs/gsv_sim_sentinel_*.log 2>/dev/null | wc -l || true
printf "%-24s" "Real-data sentinels:"
grep -l "REAL_SENTINEL_PASSED" logs/gsv_real_sentinel_*.log 2>/dev/null | wc -l || true
echo

echo "=== Result counts ==="
echo_count "Pilot fits:" results/gsv_pilot metadata.json
echo_count "Landscape cells:" results/gsv_landscape summary.json
echo_count "Simulation fits:" results/gsv_sim metadata.json
echo_count "Stability fits:" results/gsv_stability metadata.json
echo_count "Scale-ablation fits:" results/gsv_scale_ablation metadata.json
echo_count "Real-data fits:" results/gsv_real metadata.json
echo_count "Predictive fits:" results/gsv_predictive predictive_summary.json
printf "%-24s" "PF calibration:"; [[ -f results/pmmh/pf_calibration.json ]] && echo 1 || echo 0
echo_count "PMMH chains:" results/pmmh summary.json

echo
echo "Expected: pilot=7, landscape=21, simulation=350, stability=21, ablation=14, real=21, predictive=7, PF calibration=1, PMMH=4"

echo
echo "=== Incomplete SMC checkpoints ==="
python - <<'PY'
from pathlib import Path
import numpy as np
for p in Path("results").rglob("smc_result.npz"):
    try:
        with np.load(p, allow_pickle=False) as f:
            if not bool(f["complete"]):
                print(p)
    except Exception as exc:
        print("BROKEN", p, exc)
PY

echo
echo "=== Log errors ==="
grep -HniE 'Traceback|Killed|Terminated|MemoryError|ModuleNotFoundError|PBS: job killed' logs/*.log 2>/dev/null || echo "No obvious errors found."
