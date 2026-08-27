# Approximate Bayesian Computation with Generalised Spectral Discrepancies

Code and reproducibility materials for an MSc Statistics thesis on discrepancy selection for Approximate Bayesian Computation (ABC) in time-series models.

The project studies frequency-domain discrepancies based on second-order and generalised spectral information, alongside established time-domain alternatives. Experiments cover controlled nonlinear time-series models, Gaussian stochastic-volatility models, and an empirical S&P 500 application.

## Discrepancies

The main discrepancies considered are:

- `L0`: ordinary spectral discrepancy
- `L1-sq`: spectral discrepancy applied to the squared series
- `L1-abs`: spectral discrepancy applied to the absolute series
- `L2`: full Level-2 generalised spectral discrepancy
- `L2-energy`: integrated Level-2 energy discrepancy
- `auto-dcov`: auto-distance-covariance discrepancy
- `wass-sliced`: delay-embedded sliced Wasserstein discrepancy

## Repository structure

    abcgsv/
        Core implementation of models, discrepancies, SMC-ABC, PMMH,
        posterior prediction, priors, calibration and utilities.

    experiments/
        GSV simulation, S&P 500, robustness and sensitivity experiments.

    analysis/
        Scripts producing the numerical summaries used in the thesis.

    controlled_study/
        Controlled AR(1), Bilinear, GARCH and GJR-GARCH experiments,
        including posterior, landscape, fixed-time, overlap and ECF
        diagnostic code.

    figures/
        Thesis figure-generation scripts.

    hpc/
        PBS scripts used for the larger experiments on Imperial CX3.

    configs/
        Experiment configuration files.

    data/
        S&P 500 data, processed returns and data provenance.

    results/
        Saved experiment outputs and derived summaries required to
        reproduce the thesis figures and tables.

    parallel_results/
        Saved T=2000 controlled-model identification landscapes.

    posterior_full_v3/
        Summary of the repeated Bilinear/GARCH ABC posterior experiment.

    tests/
        Automated validation tests.

## Installation

The experiments were run using Python 3.12.

Using Conda:

    conda env create -f environment.yml
    conda activate abc-thesis
    python -m pip install -e .

Alternatively:

    python -m pip install -r requirements.txt
    python -m pip install -e .

## Validation

From the repository root:

    python -m pytest -q

The archived repository state passes 21 tests.

## Reproduce the analysis summaries

Run:

    python analysis/analyse_gsv_simulation.py
    python analysis/analyse_gsv_real.py
    python analysis/analyse_pmmh.py
    python analysis/analyse_gsv_extensions.py

Derived outputs are written under:

    results/analysis/

## Reproduce the thesis figures

After installing the package and generating the analysis summaries:

    python figures/make_all_thesis_figures_corrected.py --outdir thesis_figures_repro --no-archive-extract

This reproduces the main thesis figures covering:

1. Controlled-model identification landscapes
2. Bilinear/GARCH posterior performance
3. GSV one-at-a-time identification
4. GSV joint posterior comparison
5. GSV scale-channel ablation
6. S&P 500 posterior intervals
7. Repeated GSV simulation performance
8. S&P 500 posterior-predictive comparison
9. S&P 500 ABC versus PMMH comparison

The controlled-model landscape/SNR figure is also generated as a supplementary figure.

The distance-computation-cost plot is treated as optional by the figure builder.

## S&P 500 data

The empirical study uses the FRED S&P 500 series.

The repository contains:

- the downloaded source CSV;
- processed return arrays;
- metadata recording the date range and preprocessing;
- the script used to construct the dataset.

Returns are calculated as 100 times the first difference of log prices. The training mean is removed from both the training and held-out test series.

## Large-scale experiments

The repository contains the scripts and PBS files used for the original HPC runs. Many experiments are computationally expensive and do not need to be rerun merely to regenerate the thesis figures.

Saved outputs required for reproducing the final analysis and figures are included directly in `results/`.

The complete original HPC snapshot, including all raw populations and scheduler outputs, was archived separately because it is approximately 1.7 GB.

Archive SHA256:

    407736fe32df33b81b60df6a39e0b3388a27a00af7a924923b9c2cd3ef918a8e

## Reproducibility design

There are two levels of reproducibility:

1. Analysis and figure reproducibility

   The saved results in this repository are sufficient to regenerate the principal thesis analyses and all main figures without rerunning the HPC experiments.

2. Experiment reproducibility

   The source code, experiment drivers, configurations and PBS scripts needed to rerun the underlying experiments are also included.

Historical absolute HPC paths appearing inside saved JSON metadata are retained deliberately as provenance; they are not runtime dependencies.

## Historical plotting code

`figures/make_thesis_plot_options_v3_no_false_truth_lines.py` is retained as the exploratory figure-gallery script used during figure selection.

The canonical thesis figure reproduction entry point is:

    python figures/make_all_thesis_figures_corrected.py

## Original HPC documentation

`README_HPC_ORIGINAL.md`, `RUNBOOK.md` and `EXPERIMENT_DESIGN.md` preserve documentation from the computational phase of the project.
