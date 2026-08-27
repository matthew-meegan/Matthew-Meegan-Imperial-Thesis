"""
models.py
=========
Simulators for the ABC discrepancy testbeds, with a single MODELS registry that
records, per model, the true parameter, the swept-parameter grid range, and
labels. All series are constructed to have unconditional variance ~ 1 so the
variance channel is neutral before the distance functions standardise (A1).

Testbed
-------
AR1       : linear control.            X_t = phi X_{t-1} + sigma eps_t, sigma^2 = 1-phi^2.
BILINEAR  : white but nonlinearly dependent (superdiagonal form).
                                       X_t = eps_t + b X_{t-2} eps_{t-1}.
GARCH     : symmetric volatility clustering (estimate alpha, beta fixed).
                                       h_t = omega + alpha X_{t-1}^2 + beta h_{t-1}.
GJR       : LEVERAGE / asymmetric volatility (estimate the leverage gamma).
                                       h_t = omega + (alpha + gamma 1{X_{t-1}<0}) X_{t-1}^2
                                             + beta h_{t-1}.
            GJR is TIME-IRREVERSIBLE for gamma>0: the dependence of present
            volatility on the SIGN of the past shock makes sigma_j(u,v) asymmetric
            under u<->v. That antisymmetric component is the part Level 2 retains
            and auto distance covariance (transpose-symmetric weight) discards, so
            GJR is the model on which Level 2 is predicted to separate gamma more
            sharply than auto-dCov. AR/BILINEAR/symmetric-GARCH are time-reversible
            controls where no such advantage is predicted.
            (SETAR, already in the plan, is an alternative asymmetric model whose
            asymmetry sits in the conditional MEAN rather than the volatility.)
"""
import math
import numpy as np


def simulate_ar1(phi, T, rng, burn_in=500):
    n = T + burn_in
    phi = float(phi)
    sigma = math.sqrt(max(1.0 - phi ** 2, 1e-8))
    e = rng.normal(0.0, sigma, size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn_in:]


def simulate_bilinear(b, T, rng, burn_in=700):
    n = T + burn_in
    b = float(b)
    e = rng.normal(0.0, 1.0, size=n)
    x = np.zeros(n)
    x[0], x[1] = e[0], e[1]
    for t in range(2, n):
        x[t] = e[t] + b * x[t - 2] * e[t - 1]
        if not np.isfinite(x[t]) or abs(x[t]) > 1e8:
            x[t] = np.sign(x[t]) * 1e8 if np.isfinite(x[t]) else 0.0
    return x[burn_in:]


def simulate_garch_alpha(alpha, T, rng, beta=0.85, burn_in=1200):
    alpha = float(alpha); beta = float(beta)
    omega = max(1e-8, 1.0 - alpha - beta)
    n = T + burn_in
    e = rng.normal(0.0, 1.0, size=n)
    x = np.zeros(n); h = np.ones(n)
    for t in range(1, n):
        h[t] = max(omega + alpha * x[t - 1] ** 2 + beta * h[t - 1], 1e-10)
        x[t] = math.sqrt(h[t]) * e[t]
    return x[burn_in:]


def simulate_gjr_gamma(gamma, T, rng, alpha=0.05, beta=0.80, burn_in=1500):
    """
    GJR-GARCH(1,1) with the LEVERAGE parameter gamma estimated; alpha, beta fixed.
    For symmetric innovations E[1{eps<0} eps^2] = 0.5 Var, so unconditional variance
    is ~1 when omega = 1 - alpha - beta - gamma/2. Stationarity: alpha+beta+gamma/2<1.
    gamma=0 recovers the symmetric GARCH control.
    """
    gamma = float(gamma); alpha = float(alpha); beta = float(beta)
    omega = max(1e-8, 1.0 - alpha - beta - 0.5 * gamma)
    n = T + burn_in
    e = rng.normal(0.0, 1.0, size=n)
    x = np.zeros(n); h = np.ones(n)
    for t in range(1, n):
        lev = gamma if x[t - 1] < 0.0 else 0.0
        h[t] = max(omega + (alpha + lev) * x[t - 1] ** 2 + beta * h[t - 1], 1e-10)
        x[t] = math.sqrt(h[t]) * e[t]
    return x[burn_in:]


# ----------------------------------------------------------------------
# Registry: true value, swept-parameter grid range, labels
# ----------------------------------------------------------------------
MODELS = {
    "AR1": dict(
        simulate=simulate_ar1, theta0=0.50, grid=(-0.20, 0.80),
        param="phi", label="AR(1) control", reversible=True),
    "BILINEAR": dict(
        simulate=simulate_bilinear, theta0=0.50, grid=(0.00, 0.90),
        param="b", label="Bilinear (white, nonlinear)", reversible=True),
    "GARCH": dict(
        simulate=simulate_garch_alpha, theta0=0.08, grid=(0.01, 0.16),
        param="alpha", label="GARCH (symmetric)", reversible=True),
    "GJR": dict(
        simulate=simulate_gjr_gamma, theta0=0.12, grid=(0.00, 0.25),
        param="gamma", label="GJR-GARCH (leverage)", reversible=False),
}


def theta_grid(model_key, n_points=15):
    lo, hi = MODELS[model_key]["grid"]
    g = np.linspace(lo, hi, n_points)
    # ensure theta0 is exactly on the grid (needed for an exact SNR floor)
    t0 = MODELS[model_key]["theta0"]
    g = np.unique(np.concatenate([g, [t0]]))
    return g


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for k, m in MODELS.items():
        x = m["simulate"](m["theta0"], 4000, rng)
        # crude time-irreversibility probe: corr(X_t^2, X_{t-1}) (sign-sensitive)
        xt, xl = x[1:], x[:-1]
        lev = np.corrcoef(xt ** 2, xl)[0, 1]
        print(f"{k:9s} var={x.var():.3f}  acf1={np.corrcoef(x[1:],x[:-1])[0,1]:+.3f}  "
              f"corr(X_t^2,X_t-1)={lev:+.3f}  reversible={m['reversible']}")