#!/usr/bin/env bash
# Recommended launcher. It prepares and validates the project, then submits a
# dependency graph with three gates:
#   1. small seven-method pilot;
#   2. seven exact full-scale simulation sentinels (one dataset per method);
#   3. seven exact full-scale real-data sentinels (one seed per method).
# Expensive arrays cannot start unless the corresponding gates succeed.
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME="${ABC_ENV_NAME:-abc-thesis}"
QSUB_QUEUE_ARGS=()
if [[ -n "${HPC_QUEUE:-}" ]]; then
  QSUB_QUEUE_ARGS=(-q "$HPC_QUEUE")
fi

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

printf '\n[1/8] Updating environment %s\n' "$ENV_NAME"
mamba env update -n "$ENV_NAME" -f environment.yml
python -m pip install --no-deps -e .
conda list --explicit > environment_explicit.txt
python -m pip freeze > pip_freeze.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

printf '\n[2/8] Importing completed Bilinear/GARCH outputs when available\n'
bash scripts/import_existing_outputs.sh

printf '\n[3/8] Preparing frozen S&P 500 data\n'
if [[ -f data/sp500_returns.npz && -f data/sp500_returns_metadata.json && "${FORCE_DATA_REFRESH:-0}" != "1" ]]; then
  echo "Using existing frozen data/sp500_returns.npz"
elif [[ -f data/SP500_FRED.csv ]]; then
  python scripts/fetch_sp500.py --input-csv data/SP500_FRED.csv
else
  python scripts/fetch_sp500.py
fi

printf '\n[4/8] Running compilation, tests and tiny SMC smoke test\n'
python scripts/validate_project.py

printf '\n[5/8] Submitting small seven-method pilot gate\n'
PILOT_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" pbs/01_gsv_pilot.pbs)
echo "pilot=$PILOT_JOB"

# Exact full-scale tasks. Simulation indices are dataset 0 for each method;
# real-data indices are seed 0 for each method. These write to the same result
# directories as the later full arrays, so successful work is reused.
SIM_SENTINEL_INDICES=(0 50 100 150 200 250 300)
REAL_SENTINEL_INDICES=(0 3 6 9 12 15 18)
SIM_SENTINEL_JOBS=()
REAL_SENTINEL_JOBS=()

printf '\n[6/8] Submitting exact full-scale sentinel gates\n'
for idx in "${SIM_SENTINEL_INDICES[@]}"; do
  jid=$(qsub "${QSUB_QUEUE_ARGS[@]}" -v TASK_INDEX="$idx" \
    -W depend=afterok:"$PILOT_JOB" pbs/02a_gsv_sim_sentinel.pbs)
  SIM_SENTINEL_JOBS+=("$jid")
  echo "simulation_sentinel_${idx}=$jid"
done
for idx in "${REAL_SENTINEL_INDICES[@]}"; do
  jid=$(qsub "${QSUB_QUEUE_ARGS[@]}" -v TASK_INDEX="$idx" \
    -W depend=afterok:"$PILOT_JOB" pbs/03a_gsv_real_sentinel.pbs)
  REAL_SENTINEL_JOBS+=("$jid")
  echo "real_sentinel_${idx}=$jid"
done

join_colon() { local IFS=:; echo "$*"; }
SIM_SENTINEL_DEP=$(join_colon "${SIM_SENTINEL_JOBS[@]}")
REAL_SENTINEL_DEP=$(join_colon "${REAL_SENTINEL_JOBS[@]}")

printf '\n[7/8] Submitting guarded full experiment graph\n'
# Diagnostics and all simulated-GSV work wait for all seven exact T=2000,
# 1000-particle sentinels. Real-data work waits for all seven exact 2000-particle
# real-data sentinels.
LAND_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$SIM_SENTINEL_DEP" pbs/00_gsv_landscape_array.pbs)
SIM_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$SIM_SENTINEL_DEP" pbs/02_gsv_sim_array.pbs)
STAB_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$SIM_SENTINEL_DEP" pbs/08_gsv_stability_array.pbs)
SCALE_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$SIM_SENTINEL_DEP" pbs/09_gsv_scale_ablation_array.pbs)
REAL_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$REAL_SENTINEL_DEP" pbs/03_gsv_real_array.pbs)
PRED_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$REAL_JOB" pbs/04_gsv_predictive_array.pbs)
PF_CAL_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$REAL_JOB" pbs/05a_pf_calibration.pbs)
PMMH_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PF_CAL_JOB" pbs/05_pmmh_array.pbs)

CORE_ANALYSIS_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$SIM_JOB":"$PRED_JOB" pbs/06_core_analysis.pbs)
EXT_ANALYSIS_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$LAND_JOB":"$STAB_JOB":"$SCALE_JOB" pbs/10_extensions_analysis.pbs)
PMMH_ANALYSIS_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$PMMH_JOB":"$PRED_JOB" pbs/07_pmmh_analysis.pbs)
FINAL_PACKAGE_JOB=$(qsub "${QSUB_QUEUE_ARGS[@]}" -W depend=afterok:"$CORE_ANALYSIS_JOB":"$EXT_ANALYSIS_JOB":"$PMMH_ANALYSIS_JOB" pbs/11_final_package.pbs)

cat > submitted_jobs_guarded.txt <<JOBS
pilot=$PILOT_JOB
simulation_sentinels=$(IFS=,; echo "${SIM_SENTINEL_JOBS[*]}")
real_sentinels=$(IFS=,; echo "${REAL_SENTINEL_JOBS[*]}")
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

printf '\n[8/8] Guarded graph submitted\n'
cat submitted_jobs_guarded.txt
cat <<'MSG'

The large arrays are queued but cannot start until every exact full-scale
sentinel for their branch succeeds. A failed pilot or sentinel therefore stops
that branch before hundreds of jobs consume compute. Completed sentinel fits
are reused automatically by the later arrays.

Monitor with:
  bash scripts/collect_status.sh
  qstat -u "$USER"
MSG
