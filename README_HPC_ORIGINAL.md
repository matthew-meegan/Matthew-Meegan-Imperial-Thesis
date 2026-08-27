# ABC–GSV final HPC experiment suite

This repository is the self-contained final extension of the completed
one-parameter Bilinear/GARCH rejection-ABC crossover study. It implements the
remaining latent-model, SMC, real-data, predictive, robustness, and likelihood-
benchmark experiments as one Imperial PBS dependency graph.

## What is included

1. Seven-method simulated GSV pilot gate.
2. One-at-a-time identification landscapes for all three parameters.
3. Main three-parameter GSV recovery study: 50 datasets × seven methods.
4. Repeated-SMC-seed stability study on a fixed simulated dataset.
5. Dependence-only versus common-scale-channel ablation.
6. Real S&P 500 GSV application: seven methods × three SMC seeds.
7. Posterior predictive checks and a fixed 250-return holdout evaluation.
8. Automatic particle-filter noise calibration and four-chain PMMH benchmark.
9. Automated paired inference, coverage intervals, figures, diagnostics, and
   timestamped result archives.
10. Summary-level regeneration of the completed Bilinear/GARCH crossover plots.

The existing Bilinear/GARCH simulation runs are **not rerun**.

## Start here

- [`RUNBOOK.md`](RUNBOOK.md): exact Mac/HPC commands, monitoring, restart, and
  download instructions.
- [`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md): model, priors, discrepancy
  construction, scale-channel rationale, SMC algorithm, experiments, and
  interpretation rules.
- [`configs/main.json`](configs/main.json): every numerical experiment setting.

## One-command HPC submission

After uploading and unpacking:

```bash
cd ~/abc_gsv_hpc
bash scripts/setup_and_submit.sh
```

This command updates the `abc-thesis` environment, freezes the data, records the
software environment, compiles all code, runs 21 unit tests and a tiny SMC smoke
test, submits the complete job graph, and saves all job IDs.

## GSV model

```text
y_t = exp(h_t / 2) * epsilon_t
h_t = pi + phi * h_{t-1} + sigma_eta * eta_t
```

The inferred vector is `(pi, phi, sigma_eta)`. The simulation truth, expressed
for percentage log returns, is:

```text
(0.1850340372, 0.9, 0.363)
```

## Discrepancies

```text
L0
L1-sq
L1-abs
L2
L2-energy
auto-dcov
wass-sliced
```

All dependence objects are calculated on standardised returns, matching the
completed crossover experiment. Every method receives the same calibrated
log-RMS marginal channel so the volatility-level parameter remains identifiable.
A dedicated ablation measures what happens without that channel.

## Real data

The code downloads the official FRED `SP500` daily close and freezes the
requested 2016-07-15 to 2026-06-30 price window. It uses percentage log returns,
reserves the last 250 returns, and removes the training mean from train and test.
The raw licensed index series is not redistributed in this source archive.


## Imperial queue handling

The launcher submits through Imperial's routing queues by default. A specific
queue is only added when `HPC_QUEUE` is set explicitly. This avoids coupling the
project to a queue name that may not be available to every account or may change.

## Restart safety

SMC checkpoints both completed populations and within-population accepted
particles/RNG state. PMMH checkpoints every 100 iterations. Every fit has a run
specification containing data hashes and settings, preventing accidental resume
under changed code inputs or configuration.

## Preservation of the completed crossover study

At setup, `scripts/import_existing_outputs.sh` copies the existing
`~/abc_thesis/posterior_full_v3` directory, matching PBS logs, and the exact
source files used for that run into `inputs/existing_crossover/`. The bundled
`combined_summary.csv` remains available even when the old directory is absent.
The final results archive includes the entire `inputs/` directory.

## Expected experiment counts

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

Check them with:

```bash
bash scripts/collect_status.sh
```

## Main final outputs

```text
results/analysis/existing_crossover/
results/analysis/gsv_sim/
results/analysis/gsv_extensions/
results/analysis/gsv_real/
results/analysis/pmmh/
results/pmmh/pf_calibration.json
```

## Project layout

```text
abcgsv/       reusable model, discrepancy, SMC, filtering, PMMH and utility code
experiments/  one executable per experiment family
analysis/     deterministic aggregation, inference and figure scripts
pbs/          Imperial PBS job and array definitions
scripts/      setup, data preparation, validation, monitoring and packaging
configs/      frozen numerical design
tests/        unit and end-to-end smoke tests
inputs/       supplied completed-crossover summary
results/      generated outputs only
```

## Methodological references

- Beaumont, Cornuet, Marin and Robert (2009), *Adaptive approximate Bayesian
  computation*, **Biometrika** 96(4), 983–990.
- Del Moral, Doucet and Jasra (2012), *An adaptive sequential Monte Carlo method
  for approximate Bayesian computation*, **Statistics and Computing** 22,
  1009–1020.
- Frazier (2020), *Robust and Efficient Approximate Bayesian Computation: A
  Minimum Distance Approach*.
- Stan User’s Guide, stochastic-volatility model.
- FRED `SP500`, Federal Reserve Bank of St. Louis.

## Recommended guarded submission

For the first HPC launch, use:

```bash
bash scripts/setup_and_submit_guarded.sh
```

This submits the whole dependency graph in one login session but holds back the
large simulation and real-data arrays until seven exact full-scale sentinel
fits (one per discrepancy) succeed in each branch. This is safer than relying
only on the smaller pilot. Successful sentinel work is reused by the full
arrays through the existing checkpoint logic.

The original `scripts/setup_and_submit.sh` remains available but is less
conservative.
