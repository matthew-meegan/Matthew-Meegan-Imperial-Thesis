# One-session Imperial HPC runbook

This is the operational checklist for the final GSV experiment suite. The code
is designed so the entire dependency graph is submitted in one login session.
The jobs then run without an open SSH connection.

## 1. Upload from the Mac

From the Mac terminal, in the folder containing the archive:

```bash
scp abc_gsv_hpc_complete.zip \
  mm2425@login.cx3.hpc.imperial.ac.uk:~/
```

## 2. Log in and unpack

```bash
ssh mm2425@login.cx3.hpc.imperial.ac.uk
cd ~
if [[ -d abc_gsv_hpc ]]; then
  mv abc_gsv_hpc "abc_gsv_hpc_old_$(date +%Y%m%dT%H%M%S)"
fi
unzip -q abc_gsv_hpc_complete.zip
cd abc_gsv_hpc
```

This avoids mixing checkpoints or code from two project versions.

## 3. Real-data prerequisite

The project normally downloads the official FRED `SP500` CSV during setup. The
raw data are not redistributed in the archive. If the Imperial login node cannot
reach FRED, download the CSV on the Mac first:

```bash
curl -L 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500' \
  -o SP500_FRED.csv
scp SP500_FRED.csv \
  mm2425@login.cx3.hpc.imperial.ac.uk:~/abc_gsv_hpc/data/
```

The archive already contains the empty `data/` staging directory. The setup script detects `data/SP500_FRED.csv` and prepares the fixed analysis
window from it. Once `data/sp500_returns.npz` has been created, later setup runs
reuse it rather than silently changing the data. A deliberate refresh requires:

```bash
FORCE_DATA_REFRESH=1 bash scripts/setup_and_submit.sh
```

Do not refresh the data while jobs are in progress. Run-specification hashes
will reject mismatched restarts.

## 4. Validate and submit with full-scale safety gates (recommended)

```bash
bash scripts/setup_and_submit_guarded.sh
```

This is the recommended launcher. It still lets you submit the complete study
in one login session, but it does **not** release the large arrays immediately.
The dependency graph first requires:

1. the small seven-method pilot to pass;
2. one exact full-scale simulated-data fit per discrepancy to pass;
3. one exact full-scale real-data fit per discrepancy to pass.

Only then are the corresponding large arrays released. The sentinel fits use
the same output paths as the full arrays, so they are not wasted or repeated.
Their completed checkpoints are reused automatically. Job IDs are written to
`submitted_jobs_guarded.txt`.

The original less-conservative launcher remains available as:

```bash
bash scripts/setup_and_submit.sh
```

but it gates the large arrays only on the smaller pilot and is therefore not
recommended for the first HPC run.

Before submission, the launcher also copies the completed Bilinear/GARCH
`posterior_full_v3` directory, PBS logs, and source snapshot from
`~/abc_thesis` into `inputs/existing_crossover/` when that directory exists.
Set `EXISTING_CROSSOVER_ROOT` only if the old project is stored elsewhere.

The command stops before submission if environment creation, data preparation,
compilation, unit tests, or the tiny SMC smoke test fails. On success it submits:

- one seven-method pilot gate;
- 21 identification-landscape cells;
- 350 simulated GSV recovery fits;
- 21 repeated-seed simulated fits;
- 14 scale-channel ablation fits;
- 21 real-data SMC fits;
- seven posterior-predictive/holdout jobs;
- one particle-filter noise calibration at the canonical L2 real-data posterior mean;
- four PMMH chains;
- three analysis/archive jobs.

With the guarded launcher, all job IDs are written to:

```text
submitted_jobs_guarded.txt
```

By default, submission is left to Imperial's routing queues. Only force a queue after confirming its name and suitability for your account:

```bash
HPC_QUEUE=medium72 bash scripts/setup_and_submit.sh
```

## 5. Disconnect safely

After the job IDs have printed, the SSH session can be closed. PBS jobs continue
on the compute nodes.

```bash
exit
```

## 6. Check status later

```bash
cd ~/abc_gsv_hpc
bash scripts/collect_status.sh
```

Expected completed counts are:

```text
Pilot fits:             7
Landscape cells:       21
Simulation fits:      350
Stability fits:        21
Scale-ablation fits:   14
Real-data fits:        21
Predictive fits:        7
PF calibration:         1
PMMH chains:            4
```

For raw PBS status:

```bash
qstat -u mm2425
```

For obvious errors:

```bash
grep -HniE \
  'Traceback|Killed|Terminated|MemoryError|ModuleNotFoundError|PBS: job killed' \
  logs/*.log
```

## 7. Restart an interrupted task

SMC writes:

- `smc_result.npz` after each completed population;
- `smc_result_partial.npz` within a population.

Resubmitting the same task restores accepted particles, simulation count, and
RNG state. Completed tasks return immediately.

Examples:

```bash
# Simulation array task 137
qsub -J 137 pbs/02_gsv_sim_array.pbs

# Real-data task 8
qsub -J 8 pbs/03_gsv_real_array.pbs

# PMMH chain 2
qsub -J 2 pbs/05_pmmh_array.pbs
```

Array decoding is method-major.

### Simulation array, 50 datasets per method

```text
0-49       L0
50-99      L1-sq
100-149    L1-abs
150-199    L2
200-249    L2-energy
250-299    auto-dcov
300-349    wass-sliced
```

### Real and stability arrays, three seeds per method

```text
0-2        L0
3-5        L1-sq
6-8        L1-abs
9-11       L2
12-14      L2-energy
15-17      auto-dcov
18-20      wass-sliced
```

### Scale-ablation array, two settings per method

For each method, even index is dependence-only and odd index includes the common
log-RMS scale channel.

Do not delete `run_spec.json` merely to force a mismatched restart. A mismatch
means the code, data, seed, prior, distance configuration, or SMC configuration
changed. Use a new output directory or deliberately remove that entire old run.

## 8. Analysis jobs

The submission graph starts analysis automatically after prerequisites finish.
To rerun manually:

```bash
export MPLBACKEND=Agg
python analysis/analyse_gsv_simulation.py
python analysis/analyse_gsv_real.py
python analysis/analyse_gsv_extensions.py
python analysis/analyse_pmmh.py
python analysis/analyse_existing_crossover.py \
  inputs/existing_crossover/combined_summary.csv \
  --output results/analysis/existing_crossover
```

## 9. Download final results

Analysis jobs create timestamped archives in the project root. From the Mac:

```bash
scp 'mm2425@login.cx3.hpc.imperial.ac.uk:~/abc_gsv_hpc/abc_gsv_results_*.tar.gz*' .
```

Verify an archive after download:

```bash
sha256sum -c abc_gsv_results_YYYYMMDDTHHMMSSZ.tar.gz.sha256
```

On macOS, use:

```bash
shasum -a 256 abc_gsv_results_YYYYMMDDTHHMMSSZ.tar.gz
```

and compare it with the `.sha256` file.

## 10. Most important final outputs

```text
results/analysis/existing_crossover/
results/analysis/gsv_sim/dataset_level.csv
results/analysis/gsv_sim/summary.csv
results/analysis/gsv_sim/paired_vs_L2.csv
results/analysis/gsv_extensions/landscape_argmins.csv
results/analysis/gsv_extensions/stability_summary.csv
results/analysis/gsv_extensions/scale_ablation.csv
results/analysis/gsv_real/seed_level_posteriors.csv
results/analysis/gsv_real/canonical_posteriors.csv
results/analysis/gsv_real/smc_seed_stability.csv
results/analysis/gsv_real/predictive_comparison.csv
results/analysis/pmmh/summary.csv
results/pmmh/pf_calibration.json
```
