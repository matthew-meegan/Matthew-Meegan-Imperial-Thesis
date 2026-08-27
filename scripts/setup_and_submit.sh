#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME="${ABC_ENV_NAME:-abc-thesis}"

# Imperial recommends submitting through the routing queues.  Set HPC_QUEUE only
# when a specific queue has been confirmed for the account, e.g.
# HPC_QUEUE=medium72 bash scripts/setup_and_submit.sh
QSUB_QUEUE_ARGS=()
if [[ -n "${HPC_QUEUE:-}" ]]; then
  QSUB_QUEUE_ARGS=(-q "$HPC_QUEUE")
fi

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "[1/7] Updating conda environment ${ENV_NAME}"
mamba env update -n "$ENV_NAME" -f environment.yml
python -m pip install --no-deps -e .
conda list --explicit > environment_explicit.txt
python -m pip freeze > pip_freeze.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "[2/7] Importing completed Bilinear/GARCH raw outputs when available"
bash scripts/import_existing_outputs.sh

echo "[3/7] Preparing the frozen S&P 500 data window"
# Never silently change data under resumable jobs. Existing prepared data is kept
# unless FORCE_DATA_REFRESH=1 is supplied explicitly.
if [[ -f data/sp500_returns.npz && -f data/sp500_returns_metadata.json && "${FORCE_DATA_REFRESH:-0}" != "1" ]]; then
  echo "Using existing frozen data/sp500_returns.npz"
elif [[ -f data/SP500_FRED.csv ]]; then
  python scripts/fetch_sp500.py --input-csv data/SP500_FRED.csv
else
  python scripts/fetch_sp500.py
fi

echo "[4/7] Running compilation, unit tests, and tiny end-to-end SMC smoke tests"
python scripts/validate_project.py

echo "[5/7] Submitting pilot gate"
PILOT_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" pbs/01_gsv_pilot.pbs)
echo "Pilot: $PILOT_JOB"

echo "[6/7] Submitting full experiment graph"
LAND_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PILOT_JOB" pbs/00_gsv_landscape_array.pbs)
SIM_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PILOT_JOB" pbs/02_gsv_sim_array.pbs)
STAB_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PILOT_JOB" pbs/08_gsv_stability_array.pbs)
SCALE_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PILOT_JOB" pbs/09_gsv_scale_ablation_array.pbs)
REAL_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PILOT_JOB" pbs/03_gsv_real_array.pbs)
PRED_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$REAL_JOB" pbs/04_gsv_predictive_array.pbs)
PF_CAL_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$REAL_JOB" pbs/05a_pf_calibration.pbs)
PMMH_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PF_CAL_JOB" pbs/05_pmmh_array.pbs)

echo "Landscape:  $LAND_JOB"
echo "Simulation: $SIM_JOB"
echo "Stability:  $STAB_JOB"
echo "Ablation:   $SCALE_JOB"
echo "Real data:  $REAL_JOB"
echo "Predictive: $PRED_JOB"
echo "PF calibration: $PF_CAL_JOB"
echo "PMMH:           $PMMH_JOB"

CORE_ANALYSIS_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$SIM_JOB":"$PRED_JOB" pbs/06_core_analysis.pbs)
EXT_ANALYSIS_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$LAND_JOB":"$STAB_JOB":"$SCALE_JOB" pbs/10_extensions_analysis.pbs)
PMMH_ANALYSIS_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PMMH_JOB":"$PRED_JOB" pbs/07_pmmh_analysis.pbs)

echo "Core analysis:       $CORE_ANALYSIS_JOB"
echo "Extension analysis:  $EXT_ANALYSIS_JOB"
echo "PMMH analysis:       $PMMH_ANALYSIS_JOB"
FINAL_PACKAGE_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$CORE_ANALYSIS_JOB":"$EXT_ANALYSIS_JOB":"$PMMH_ANALYSIS_JOB" pbs/11_final_package.pbs)
echo "Final package:        $FINAL_PACKAGE_JOB"

cat > submitted_jobs.txt <<JOBS
pilot=$PILOT_JOB
landscape=$LAND_JOB
simulation=$SIM_JOB
stability=$STAB_JOB
scale_ablation=$SCALE_JOB
real=$REAL_JOB
predictive=$PRED_JOB
pf_calibration=$PF_CAL_JOB
pmmh=$PMMH_JOB
core_analysis=$CORE_ANALYSIS_JOB
extension_analysis=$EXT_ANALYSIS_JOB
pmmh_analysis=$PMMH_ANALYSIS_JOB
final_package=$FINAL_PACKAGE_JOB
JOBS

echo "[7/7] Submitted. Job IDs saved to submitted_jobs.txt"
echo "Use: bash scripts/collect_status.sh"
