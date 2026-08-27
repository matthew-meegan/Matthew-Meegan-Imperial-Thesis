# Final experiment design and assumptions

## Purpose

The completed Bilinear/GARCH rejection-ABC study isolates discrepancy behaviour
in one-dimensional controlled problems. This extension asks whether the same
seven discrepancies support three-parameter inference in a latent
stochastic-volatility model and whether the resulting posteriors are useful on
real financial returns.

The suite deliberately separates three questions:

1. **Identification under known truth:** can each discrepancy recover all three
   GSV parameters under SMC-ABC?
2. **Algorithmic stability:** do independent SMC runs on the same data reach
   similar posteriors and tolerances?
3. **Empirical usefulness:** do real-data posteriors reproduce volatility,
   tails, nonlinear dependence, and held-out predictive behaviour?

## GSV model

The model is

\[
y_t = \exp(h_t/2)\epsilon_t,
\qquad
h_t = \pi + \phi h_{t-1} + \sigma_\eta \eta_t,
\]

where \(\epsilon_t,\eta_t\stackrel{iid}{\sim}N(0,1)\),
\(0<\phi<1\), and \(\sigma_\eta>0\).

The inferred parameter is

\[
\theta=(\pi,\phi,\sigma_\eta).
\]

The stationary latent-log-variance moments are

\[
E(h_t)=\frac{\pi}{1-\phi},
\qquad
\operatorname{Var}(h_t)=\frac{\sigma_\eta^2}{1-\phi^2}.
\]

## Simulation truth and return units

The reference stochastic-volatility design uses
\((\pi,\phi,\sigma_\eta)=(-0.736,0.9,0.363)\) when returns are in raw units.
The empirical application uses percentage log returns. Multiplying returns by
100 adds \(2\log(100)\) to latent log variance, which changes the intercept to

\[
\pi_{\%}=-0.736+(1-0.9)\,2\log(100)=0.1850340372.
\]

The simulation truth is therefore

```text
pi        = 0.1850340372
phi       = 0.9000000000
sigma_eta = 0.3630000000
```

## Priors

```text
pi        ~ Normal(0, 1)
phi       ~ Uniform(0.5, 0.999)
sigma_eta ~ Uniform(0.02, 1.5)
```

Bounded parameters are transformed to the real line for SMC and PMMH proposals.
Importance weights and posterior densities include the transformation Jacobian.

## Discrepancies

All seven dependence components use standardised returns so that they compare
dependence rather than unconditional scale:

1. `L0`: smoothed log-periodogram of raw standardised returns.
2. `L1-sq`: smoothed log-periodogram of squared standardised returns.
3. `L1-abs`: smoothed log-periodogram of absolute standardised returns.
4. `L2`: full lagged ECF dependence surfaces.
5. `L2-energy`: lagwise weighted energy of each ECF surface.
6. `auto-dcov`: lagwise unbiased auto-distance-covariance profile.
7. `wass-sliced`: sliced Wasserstein distance on lag-3 delay embeddings.

The lag set is \(1,\ldots,5\). The ECF grid has 15 points on each axis. The
sliced-Wasserstein comparator uses 64 deterministic projections.

## Common scale channel

Standardisation removes the overall return scale. In this model, changing the
latent level \(\pi\) largely rescales returns. A dependence-only discrepancy
therefore cannot reliably identify \(\pi\).

Every method receives the same marginal component:

\[
d_{\text{scale}}
=
\left|
\log\sqrt{T^{-1}\sum y_t^2}
-
\log\sqrt{T^{-1}\sum z_t^2}
\right|.
\]

For method \(m\), the final discrepancy is

\[
d_m
=
\sqrt{
\left(\frac{d_{m,\text{dep}}}{s_{m,\text{dep}}}\right)^2
+
\left(\frac{d_{\text{scale}}}{s_{\text{scale}}}\right)^2
},
\]

where the scales are medians of prior-predictive calibration distances. The
parameter draws and simulation seeds used for calibration are identical across
methods. The scale-ablation experiment quantifies the effect of omitting this
channel.

## SMC-ABC

The implementation is an adaptive ABC population Monte Carlo algorithm:

- population 1 samples from the prior under an initial prior-predictive
  tolerance;
- later populations sample ancestors by the previous importance weights;
- transformed particles are perturbed by twice the weighted covariance;
- the tolerance is the weighted median accepted distance;
- importance weights use the prior density divided by the Gaussian-mixture
  proposal density in transformed coordinates;
- stopping occurs at the population cap, a configured acceptance floor, or a
  nearly unchanged tolerance under low acceptance.

Each fit stores final weighted particles rather than pretending they are
unweighted draws.

### Restart semantics

- completed-population state is stored in `smc_result.npz`;
- within-population state is stored in `smc_result_partial.npz`;
- run specifications include data hashes, seeds, priors, model settings,
  distance settings, and SMC settings;
- incompatible restarts fail loudly.

## Experiments

### A. Pilot gate

One simulated dataset at \(T=500\), 300 particles, five populations, all seven
methods. This is an operational gate, not a reported performance result.

### B. One-at-a-time landscapes

For one fixed \(T=2000\) simulated dataset, vary each parameter while holding the
other two at truth. At every grid value average 80 distances. This diagnoses
whether the observed-to-simulated discrepancy has its minimum near truth and
where identification is flat or confounded.

### C. Main simulated recovery study

- \(T=2000\)
- 50 independent observed datasets
- seven discrepancies
- 1,000 SMC particles
- at most eight populations
- 90% credible intervals

Primary outputs are parameter-specific bias, RMSE, MAE, interval width, coverage
with Wilson intervals, simulations, runtime, ESS, and paired MSE differences
against L2 using the same 50 observed datasets.

### D. SMC seed stability

For one fixed simulated \(T=2000\) dataset, repeat each method under three SMC
seeds. This separates Monte Carlo variation from observed-dataset variation.

### E. Scale-channel ablation

Fit one fixed simulated dataset with and without the common log-RMS channel for
all methods. The primary expected effect is prior-like uncertainty for \(\pi\)
under dependence-only inference.

### F. Real S&P 500 application

The official FRED `SP500` daily close is converted to percentage log returns.
The fixed requested price window is 2016-07-15 through 2026-06-30. The final 250
returns are held out. The training-return mean is subtracted from both train and
test because the GSV observation equation has no mean parameter.

Every method is fitted under three SMC seeds. Seed 0 is pre-specified as the
canonical posterior for formal posterior-predictive and holdout comparison.
Seeds 1 and 2 are algorithmic-stability replicates. Equal pooling is retained
only as a descriptive sensitivity output because adaptive runs can end at
slightly different tolerances.

### G. Posterior predictive and holdout evaluation

Training-sample posterior predictive checks cover:

- standard deviation;
- skewness and excess kurtosis;
- 1%, 5%, 95%, and 99% quantiles;
- absolute-return ACF at lags 1, 5, 10, 20;
- squared-return ACF at lags 1, 5, 10, 20.

The held-out evaluation reports:

- sequential log predictive score over 250 trading days;
- mean log score;
- variance-forecast RMSE against squared returns.

The log score is primary; squared returns are a noisy volatility proxy, so the
variance RMSE is supplementary.

### H. PMMH benchmark

A bootstrap particle filter estimates the likelihood under exactly the same GSV
model and priors. Before PMMH, the code evaluates log-likelihood noise at the canonical real-data L2 ABC posterior mean. It estimates the variance of the log
likelihood at particle counts 250, 500, 1,000 and 2,000, selecting the smallest
candidate below the configured variance target when possible.

Four adaptive random-walk PMMH chains then run for 12,000 iterations, with 4,000
burn-in and thinning by two. Outputs include posterior summaries, acceptance,
split-\(\hat R\), and a rough autocorrelation-based ESS.

PMMH is a benchmark under the assumed model, not ground truth for real data.
Disagreement can reflect ABC approximation, insufficient discrepancy
information, PMMH Monte Carlo error, or model misspecification.

## Interpretation rules

- Do not rank methods by point RMSE without interval width and coverage.
- On real data, do not use language implying known parameter truth.
- Do not call equal pooling of adaptive SMC seeds an exact posterior.
- Treat coverage from 50 datasets with binomial uncertainty.
- Emphasise paired effect sizes and confidence intervals, not only p-values.
- Treat L0 as a negative/control comparator when nonlinear dependence carries
  identification.
- Describe Level 1 methods as inexpensive model-aligned benchmarks.
- Describe Level 2 as a general dependence comparator whose value is robustness
  across structures, not guaranteed universal dominance.
