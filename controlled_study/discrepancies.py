"""
discrepancies.py
================
Shared discrepancy hierarchy and spectral helpers for the ABC frequency-domain
discrepancy thesis. SINGLE canonical source for the distance functions, imported
by every model notebook (bilinear, AR, SETAR, GARCH, SV) so that cross-model
comparisons use byte-identical code.

Hierarchy
---------
Level 0 : ordinary second-order spectral distance on the raw series X_t.
Level 1 : the same spectral distance on a fixed nonlinear transform (X_t^2, |X_t|).
Level 2 : generalised-spectral distance from the empirical characteristic function
          (ECF), dependence-only (Hong 1999, sigma_j). "Summary-free" in the sense
          of comparing a functional dependence object over lags and CF arguments,
          not a low-dimensional hand-picked summary.

Design choices (fixed assumptions; NOT tuned per dataset)
---------------------------------------------------------
A1. All DISTANCE functions standardise each series to zero mean / unit variance
    before computing (standardize=True), neutralising the variance channel
    uniformly across all levels so distances respond to dependence STRUCTURE,
    not scale.
A2. The spectral FEATURE function does NOT standardise (used for diagnostics
    where the variance level is the point).
A3. Level 2 uses dependence-only sigma_j(u,v) = phi_j(u,v) - phi(u) phi(v); it is
    zero under serial independence and isolates serial dependence.
A4. Level 2 tuning fixed by rule: lags 1..L (L=5), Bartlett lag weights, a fixed
    (u,v) grid with Gaussian argument weights.
A5. obs and sim are always evaluated on the SAME grid (valid distance).

Requires only numpy.
"""
import numpy as np


def _standardize(x):
    x = np.asarray(x, dtype=float)
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 0 else x - np.mean(x)


def sample_acf(x, max_lag=40):
    """Sample autocorrelation up to max_lag (diagnostic; weak-stationarity assumed)."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    denom = np.sum(x ** 2)
    if denom <= 0:
        return np.full(max_lag + 1, np.nan)
    out = np.empty(max_lag + 1)
    out[0] = 1.0
    for lag in range(1, max_lag + 1):
        out[lag] = np.sum(x[lag:] * x[:-lag]) / denom
    return out


def one_sided_periodogram(x):
    """One-sided periodogram via FFT; demeaned; zero frequency dropped."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)
    fft = np.fft.rfft(x)
    power = (np.abs(fft) ** 2) / n
    freqs = np.fft.rfftfreq(n, d=1.0)
    return freqs[1:], power[1:]


def moving_average_smooth(values, window=7):
    """Moving-average smoother for the raw periodogram (odd window)."""
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("Use an odd smoothing window, e.g. 3, 5, 7.")
    pad = window // 2
    padded = np.pad(values, pad_width=pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def log_periodogram_feature(x, smooth_window=7, eps=1e-8, normalise_power=False):
    """Smoothed log-periodogram feature. Does NOT standardise (see A2)."""
    freqs, power = one_sided_periodogram(x)
    ps = moving_average_smooth(power, window=smooth_window)
    if normalise_power:
        tot = np.sum(ps)
        if tot <= 0:
            return freqs, np.full_like(ps, np.nan)
        ps = ps / tot
    return freqs, np.log(ps + eps)


# ----------------------------------------------------------------------
# Level 0
# ----------------------------------------------------------------------
def log_periodogram_distance(x_obs, x_sim, smooth_window=7, eps=1e-8, standardize=True):
    """
    Level 0: RMSE between smoothed log-periodograms of the (standardised) raw series.
    With standardize=True the variance level is fixed, so this compares spectral SHAPE.
    """
    if standardize:
        x_obs = _standardize(x_obs)
        x_sim = _standardize(x_sim)
    _, fo = log_periodogram_feature(x_obs, smooth_window, eps, normalise_power=False)
    _, fs = log_periodogram_feature(x_sim, smooth_window, eps, normalise_power=False)
    m = min(len(fo), len(fs))
    diff = fo[:m] - fs[:m]
    return float(np.sqrt(np.mean(diff ** 2)))


# ----------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------
def transformed_spectral_distance(x_obs, x_sim, transform,
                                  smooth_window=7, eps=1e-8, standardize=True):
    """
    Level 1: Level-0 distance applied to a fixed nonlinear transform of the series,
    e.g. transform = lambda z: np.asarray(z, float)**2  (squared returns), or np.abs.
    """
    return log_periodogram_distance(transform(x_obs), transform(x_sim),
                                    smooth_window, eps, standardize)


# ----------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------
def _sigma_j(x, j, u_grid, v_grid):
    """
    Empirical dependence-only generalised covariance at lag j (Hong 1999):
        sigma_j(u,v) = phi_j(u,v) - phi(u) phi(v),
    evaluated on the (u_grid x v_grid) mesh. Returns complex array (P, Q).
    """
    xt = x[j:]
    xtm = x[:-j]
    m = len(xt)
    A = np.exp(1j * np.outer(xt, u_grid))    # (m, P)
    B = np.exp(1j * np.outer(xtm, v_grid))   # (m, Q)
    phi_joint = (A.T @ B) / m                # (P, Q)
    phi_u = A.mean(axis=0)
    phi_v = B.mean(axis=0)
    return phi_joint - np.outer(phi_u, phi_v)


def ecf_dependence_distance(x_obs, x_sim, lags=(1, 2, 3, 4, 5),
                            grid_max=3.5, n_grid=15, weight_scale=1.0,
                            standardize=True):
    """
    Level 2: dependence-only ECF / generalised-spectral distance.

        rho = sum_j w(j) * sum_{a,b} W(u_a) W(v_b) |sigma_j^obs(u_a,v_b) - sigma_j^sim|^2
              / sum_j w(j)

    with Bartlett lag weights w(j) = 1 - j/(L+1) and Gaussian argument weights
    W(u) = exp(-0.5 (u/weight_scale)^2). Fixed (u,v) grid (A4, A5). For standardised
    data weight_scale=1.0 is ~ the median heuristic.

    Zero under serial independence; sensitive to linear AND nonlinear pairwise
    dependence, so it is a strict generalisation of the second-order spectrum.
    """
    if standardize:
        x_obs = _standardize(x_obs)
        x_sim = _standardize(x_sim)
    u = np.linspace(-grid_max, grid_max, n_grid)
    v = u.copy()
    Wu = np.exp(-0.5 * (u / weight_scale) ** 2)
    Wgrid = np.outer(Wu, Wu)
    L = max(lags)
    num = 0.0
    den = 0.0
    for j in lags:
        so = _sigma_j(x_obs, j, u, v)
        ss = _sigma_j(x_sim, j, u, v)
        Dj = np.sum(Wgrid * np.abs(so - ss) ** 2)
        wj = 1.0 - j / (L + 1)
        num += wj * Dj
        den += wj
    return float(num / den)

# ----------------------------------------------------------------------
# Level 2 — prepared/observed form (for ABC: precompute obs once)
# ----------------------------------------------------------------------
def ecf_prepare_observed(x_obs, lags=(1, 2, 3, 4, 5), grid_max=3.5, n_grid=15,
                         weight_scale=1.0, standardize=True):
    """
    Precompute everything about the OBSERVED series needed for the Level-2 distance,
    so ABC does not recompute it on every draw. Returns a dict consumed by
    ecf_distance_to_prepared. obs and sim are guaranteed to share the same grid (A5).
    """
    xo = _standardize(x_obs) if standardize else np.asarray(x_obs, dtype=float)
    u = np.linspace(-grid_max, grid_max, n_grid)
    Wu = np.exp(-0.5 * (u / weight_scale) ** 2)
    Wgrid = np.outer(Wu, Wu)
    L = max(lags)
    lag_w = {j: 1.0 - j / (L + 1) for j in lags}
    sigma_obs = {j: _sigma_j(xo, j, u, u) for j in lags}
    return {"u": u, "Wgrid": Wgrid, "lags": tuple(lags), "lag_w": lag_w,
            "sigma_obs": sigma_obs, "standardize": standardize}


def ecf_distance_to_prepared(prep, x_sim):
    """Level-2 distance between a prepared observed object and a simulated series."""
    xs = _standardize(x_sim) if prep["standardize"] else np.asarray(x_sim, dtype=float)
    u = prep["u"]; Wgrid = prep["Wgrid"]
    num = 0.0; den = 0.0
    for j in prep["lags"]:
        ss = _sigma_j(xs, j, u, u)
        Dj = np.sum(Wgrid * np.abs(prep["sigma_obs"][j] - ss) ** 2)
        wj = prep["lag_w"][j]
        num += wj * Dj; den += wj
    return float(num / den)


# ======================================================================
# COMPARATOR 1 (time domain): auto distance covariance  [exp 12 baseline]
# ======================================================================
# Exact relationship to Level 2 (the basis of the comparison)
# -----------------------------------------------------------
# Szekely, Rizzo & Bakirov (2007) give the ECF integral representation of the
# squared distance covariance between two scalars X, Y:
#
#     dCov^2(X, Y) = INT INT |phi_{X,Y}(u,v) - phi_X(u) phi_Y(v)|^2 w(u,v) du dv,
#                    w(u,v) = 1 / (pi^2 u^2 v^2).
#
# With X = X_t, Y = X_{t-j} of a strictly stationary series (phi_X = phi_Y = phi)
# the integrand is EXACTLY |sigma_j(u,v)|^2, the same Hong (1999) object Level 2
# uses. Hence the lag-j auto distance covariance is
#
#     V(j) := dCov^2(X_t, X_{t-j}) = INT INT |sigma_j(u,v)|^2 / (pi^2 u^2 v^2) du dv.
#
# So auto-dCov is the TIME-DOMAIN TWIN of Level 2: both are functionals of the
# same sigma_j. They differ only in (i) the argument weight (singular dCov weight
# vs Level 2's Gaussian) and (ii) the order of operations -- Level 2 differences
# the full sigma_j SURFACE then integrates, whereas auto-dCov collapses each lag
# to the SCALAR V(j) first and then differences. The closed-form double-centred
# distance-matrix estimator below is the exact value of the (singular) integral,
# so the 1/(u^2 v^2) kernel is never evaluated numerically.
#
# Key consequence to document: the dCov weight is SYMMETRIC in (u,v), so V(j) is
# invariant to sigma_j(u,v) -> sigma_j(v,u). Any dependence carried in the
# u<->v ANTISYMMETRIC part of sigma_j (leverage / sign asymmetry, as in
# GJR/EGARCH) is invisible to auto-dCov but visible to Level 2. That is the
# pre-registered region where Level 2 should dominate.
#
# Everything else is held identical to Level 2 (lags 1..L, Bartlett weights,
# internal standardisation A1, (X_t, X_{t-j}) pairing, sum_j w(j) normalisation),
# so the comparison isolates surface-vs-scalar, not unrelated machinery.
#
# Literature: Szekely-Rizzo-Bakirov (2007); Szekely & Rizzo (2014, unbiased
# U-statistic); Zhou (2012, time-series ADCV); Fokianos & Pitsillou (2017, 2018,
# lag-aggregated portmanteau); Davis, Matsui, Mikosch & Wan (2018). An O(n log n)
# univariate algorithm (Huo & Szekely 2016) exists if ever needed inside ABC at
# very large T; the O(n^2)-time, O(block*n)-memory estimator below is exact and
# sufficient for landscape/scaling and moderate-T ABC.

def _dcov_sums(x, y, block=1024):
    """
    Pairwise-distance sums for univariate x, y WITHOUT materialising the n x n
    matrices. With a_kl = |x_k - x_l|, b_kl = |y_k - y_l| returns
        a_row[k] = sum_l a_kl,  b_row[k] = sum_l b_kl,  S1 = sum_{k,l} a_kl b_kl.
    O(n^2) time, O(block*n) memory. Returns (a_row, b_row, S1, n).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    a_row = np.empty(n)
    b_row = np.empty(n)
    S1 = 0.0
    for s in range(0, n, block):
        e = min(s + block, n)
        ax = np.abs(x[s:e, None] - x[None, :])   # (bsz, n)
        by = np.abs(y[s:e, None] - y[None, :])   # (bsz, n)
        a_row[s:e] = ax.sum(axis=1)
        b_row[s:e] = by.sum(axis=1)
        S1 += float(np.einsum("ij,ij->", ax, by))
    return a_row, b_row, S1, n


def _dcov2(x, y, estimator="unbiased", block=1024):
    """
    Squared sample distance covariance of univariate x, y.

    estimator="biased"   : Szekely-Rizzo (2007) V-statistic; always >= 0.
    estimator="unbiased" : Szekely-Rizzo (2014) U-statistic (bias-corrected);
                           unbiased for dCov^2, may be slightly NEGATIVE near
                           independence (expected, not an error: the discrepancy
                           differences and squares V(j)). Needs n >= 4.

    Both assembled from the same (S1, S2, S3) sums; the self-test validates them
    against explicit double-/U-centring to ~1e-9.
    """
    a_row, b_row, S1, n = _dcov_sums(x, y, block=block)
    if n < 4:
        return 0.0
    S2 = float(a_row.sum() * b_row.sum())   # a.. * b..
    S3 = float(np.dot(a_row, b_row))        # sum_k a_k. b_k.
    if estimator == "biased":
        val = (S1 - (2.0 / n) * S3 + S2 / (n * n)) / (n * n)
    elif estimator == "unbiased":
        val = (S1 - (2.0 / (n - 2)) * S3 + S2 / ((n - 1) * (n - 2))) / (n * (n - 3))
    else:
        raise ValueError("estimator must be 'biased' or 'unbiased'")
    return float(val)


def auto_dcov_profile(x, lags=(1, 2, 3, 4, 5), standardize=True,
                      estimator="unbiased", block=1024):
    """
    Auto distance-covariance profile V(j) = dCov^2(X_t, X_{t-j}) for j in lags,
    on the (standardised, A1) series. Zero in expectation iff X_t, X_{t-j} are
    independent; strictly positive under linear OR nonlinear pairwise dependence,
    so it detects white-but-dependent structure (bilinear, GARCH) invisible to L0.
    """
    x = _standardize(x) if standardize else np.asarray(x, dtype=float)
    out = np.empty(len(lags))
    for i, j in enumerate(lags):
        out[i] = _dcov2(x[j:], x[:-j], estimator=estimator, block=block)
    return out


def auto_dcov_distance(x_obs, x_sim, lags=(1, 2, 3, 4, 5), standardize=True,
                       estimator="unbiased", block=1024):
    """
    Time-domain analogue of the Level-2 distance: Bartlett-weighted squared
    difference of the auto distance-covariance PROFILES,
        rho_T = sum_j w(j) (V_obs(j) - V_sim(j))^2 / sum_j w(j),  w(j)=1-j/(L+1).
    Structurally identical to ecf_dependence_distance except each lag's sigma_j is
    reduced to the scalar V(j) before differencing. Raw scale differs from Level 2;
    only each discrepancy's own landscape/posterior behaviour is compared.
    """
    Vo = auto_dcov_profile(x_obs, lags, standardize, estimator, block)
    Vs = auto_dcov_profile(x_sim, lags, standardize, estimator, block)
    L = max(lags)
    w = np.array([1.0 - j / (L + 1) for j in lags], dtype=float)
    return float(np.sum(w * (Vo - Vs) ** 2) / np.sum(w))


def auto_dcov_prepare_observed(x_obs, lags=(1, 2, 3, 4, 5), standardize=True,
                               estimator="unbiased", block=1024):
    """Precompute the observed auto-dCov profile once for ABC (cf. ecf_prepare_observed)."""
    Vo = auto_dcov_profile(x_obs, lags, standardize, estimator, block)
    L = max(lags)
    w = np.array([1.0 - j / (L + 1) for j in lags], dtype=float)
    return {"lags": tuple(lags), "V_obs": Vo, "w": w, "den": float(w.sum()),
            "standardize": standardize, "estimator": estimator, "block": block}


def auto_dcov_distance_to_prepared(prep, x_sim):
    """auto-dCov distance between a prepared observed object and a simulated series."""
    Vs = auto_dcov_profile(x_sim, prep["lags"], prep["standardize"],
                           prep["estimator"], prep["block"])
    num = float(np.sum(prep["w"] * (prep["V_obs"] - Vs) ** 2))
    return float(num / prep["den"])


# ======================================================================
# COMPARATOR 2 (ABC-native): Wasserstein distance on a delay reconstruction
# ======================================================================
# The recognised summary-free ABC discrepancy is the Wasserstein distance
# (Bernton, Jacob, Gerber & Robert 2019, JRSS-B). The plain Wasserstein distance
# between the empirical marginals is permutation-invariant and therefore blind to
# serial dependence, so for time series Bernton et al. use a DELAY RECONSTRUCTION
# (time-delay / Takens embedding): map the scalar series to the cloud of vectors
#
#     z_t = (X_t, X_{t-1}, ..., X_{t-k+1}),  t = k-1, ..., T-1
#
# and compare the two empirical point clouds in R^k by the p-Wasserstein distance.
# The embedding order k is Wasserstein-ABC's analogue of the lag truncation L:
# it captures dependence up to lag k-1. We standardise first (A1) so, as with the
# other levels, the variance channel is neutralised.
#
# Two solvers, same underlying object (validated against each other in self-test):
#   solver="exact"  : optimal assignment (scipy.optimize.linear_sum_assignment) on
#                     the p-cost matrix between equal-size clouds -> exact W_p.
#                     O(n^3); ground truth, used at moderate T and for validation.
#   solver="sliced" : sliced-Wasserstein (Nadjahi et al. 2020, "ABC with the
#                     Sliced-Wasserstein Distance"): average of 1-D Wasserstein
#                     distances over random projections. O(n_proj * n log n);
#                     scalable default for large T and for ABC. Deterministic
#                     given proj_seed; n_proj is an accuracy knob (more is better),
#                     not a model-fit knob.
# (The Hilbert-ordering solver of Gerber & Chopin 2015, used in Bernton et al.,
#  is the alternative scalable route; the sliced approximation is used here as it
#  is parameter-light and numerically robust in pure numpy.)
#
# Documented limitation to report (not hide): Wasserstein on a k-dim embedding is
# subject to the curse of dimensionality, so raising k to match Level 2's lag
# horizon trades dependence coverage against estimation noise; report a small
# sensitivity over k. Default k=3 covers the testbed memory (AR order 1, bilinear
# lag 2, GARCH short memory) while keeping the cloud low-dimensional.

def delay_embed(x, k=3, standardize=True):
    """
    Time-delay (Takens) embedding of a scalar series into R^k:
    rows are (X_t, X_{t-1}, ..., X_{t-k+1}). Returns (T-k+1, k). Standardises (A1).
    """
    x = _standardize(x) if standardize else np.asarray(x, dtype=float)
    T = x.size
    if T < k:
        return np.empty((0, k))
    # columns: lag 0, 1, ..., k-1
    cols = [x[k - 1 - j: T - j] for j in range(k)]
    return np.column_stack(cols)


def _wasserstein_exact(Zo, Zs, p=2):
    """Exact p-Wasserstein between two equal-size point clouds via optimal assignment."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:  # pragma: no cover
        raise ImportError("solver='exact' needs scipy; use solver='sliced' for a "
                          "pure-numpy alternative.") from exc
    no, ns = Zo.shape[0], Zs.shape[0]
    if no == 0 or ns == 0:
        return 0.0
    # squared Euclidean -> take to power p/2 to get ||.||^p
    d2 = ((Zo[:, None, :] - Zs[None, :, :]) ** 2).sum(-1)   # (no, ns)
    C = d2 ** (p / 2.0)
    ri, ci = linear_sum_assignment(C)
    # balanced (no == ns); mean cost is the Monge cost of the optimal coupling
    return float((C[ri, ci].mean()) ** (1.0 / p))


def _sliced_directions(k, n_proj, seed):
    rng = np.random.default_rng(seed)
    if k == 1:
        return np.ones((1, 1))
    d = rng.normal(size=(n_proj, k))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d


def _wasserstein_sliced(Zo, Zs, p=2, n_proj=64, seed=12345, _dirs=None):
    """
    Sliced p-Wasserstein between two equal-size clouds: mean over random 1-D
    projections of the 1-D p-Wasserstein (exact via sorting), then ^(1/p).
    """
    no, ns = Zo.shape[0], Zs.shape[0]
    if no == 0 or ns == 0:
        return 0.0
    k = Zo.shape[1]
    dirs = _sliced_directions(k, n_proj, seed) if _dirs is None else _dirs
    po = np.sort(Zo @ dirs.T, axis=0)   # (no, n_proj) sorted per projection
    ps = np.sort(Zs @ dirs.T, axis=0)
    if no == ns:
        cost = np.mean(np.abs(po - ps) ** p)            # average over points & projections
    else:
        # unequal sizes: compare on a common quantile grid
        q = (np.arange(max(no, ns)) + 0.5) / max(no, ns)
        oi = np.interp(q, (np.arange(no) + 0.5) / no, np.arange(no)).astype(int)
        si = np.interp(q, (np.arange(ns) + 0.5) / ns, np.arange(ns)).astype(int)
        cost = np.mean(np.abs(po[oi] - ps[si]) ** p)
    return float(cost ** (1.0 / p))


def wasserstein_delay_distance(x_obs, x_sim, k=3, p=2, solver="sliced",
                               n_proj=64, proj_seed=12345, standardize=True):
    """
    Wasserstein-ABC comparator: p-Wasserstein distance between the delay
    reconstructions (embedding order k) of obs and sim. See module notes above.
    solver in {"sliced" (default, scalable), "exact" (ground truth, O(n^3))}.
    """
    Zo = delay_embed(x_obs, k=k, standardize=standardize)
    Zs = delay_embed(x_sim, k=k, standardize=standardize)
    if solver == "exact":
        return _wasserstein_exact(Zo, Zs, p=p)
    if solver == "sliced":
        return _wasserstein_sliced(Zo, Zs, p=p, n_proj=n_proj, seed=proj_seed)
    raise ValueError("solver must be 'sliced' or 'exact'")


def wasserstein_prepare_observed(x_obs, k=3, p=2, solver="sliced",
                                 n_proj=64, proj_seed=12345, standardize=True):
    """
    Precompute the observed delay embedding (and, for sliced, the fixed projection
    directions and sorted observed projections) once for ABC.
    """
    Zo = delay_embed(x_obs, k=k, standardize=standardize)
    prep = {"k": k, "p": p, "solver": solver, "standardize": standardize, "Zo": Zo}
    if solver == "sliced":
        dirs = _sliced_directions(k, n_proj, proj_seed)
        prep["dirs"] = dirs
        prep["po"] = np.sort(Zo @ dirs.T, axis=0)
        prep["n_proj"] = n_proj
    return prep


def wasserstein_distance_to_prepared(prep, x_sim):
    """Wasserstein-delay distance between a prepared observed object and a simulated series."""
    Zs = delay_embed(x_sim, k=prep["k"], standardize=prep["standardize"])
    if prep["solver"] == "exact":
        return _wasserstein_exact(prep["Zo"], Zs, p=prep["p"])
    # sliced, reusing stored directions and pre-sorted observed projections
    po = prep["po"]; p = prep["p"]
    no, ns = po.shape[0], Zs.shape[0]
    if no == 0 or ns == 0:
        return 0.0
    ps = np.sort(Zs @ prep["dirs"].T, axis=0)
    if no == ns:
        cost = np.mean(np.abs(po - ps) ** p)
    else:
        q = (np.arange(max(no, ns)) + 0.5) / max(no, ns)
        oi = np.interp(q, (np.arange(no) + 0.5) / no, np.arange(no)).astype(int)
        si = np.interp(q, (np.arange(ns) + 0.5) / ns, np.arange(ns)).astype(int)
        cost = np.mean(np.abs(po[oi] - ps[si]) ** p)
    return float(cost ** (1.0 / p))


# ======================================================================
# DIAGNOSTIC: L2-energy -- Gaussian-weighted scalar collapse of Level 2
# ======================================================================
# This is NOT a cheaper external competitor; it is a within-method ablation used
# to attribute any Level-2 advantage to the SURFACE specifically. It collapses
# each lag's dependence surface to the scalar energy
#       E_j(x) = sum_{u,v} W(u) W(v) |sigma_j(u,v)|^2
# under the SAME Gaussian weight as Level 2, then differences:
#       rho = sum_j w(j) (E_j^obs - E_j^sim)^2 / sum_j w(j).
# Holding the weight identical to Level 2, the ONLY difference from Level 2 is
# surface-vs-scalar (Level 2 differences the surface then integrates; L2-energy
# integrates then differences). Comparing Level 2 to L2-energy isolates the value
# of keeping the full surface; comparing L2-energy to auto-dCov isolates the
# weight/moment effect (Gaussian vs the singular dCov weight). On time-reversible
# models the surface effect should be small; on GJR (leverage) it is where Level 2
# is predicted to separate the parameter more sharply.

def _ecf_energy_profile(x, lags, u, Wgrid, standardize):
    x = _standardize(x) if standardize else np.asarray(x, dtype=float)
    out = {}
    for j in lags:
        s = _sigma_j(x, j, u, u)
        out[j] = float(np.sum(Wgrid * np.abs(s) ** 2))
    return out


def ecf_energy_distance(x_obs, x_sim, lags=(1, 2, 3, 4, 5), grid_max=3.5,
                        n_grid=15, weight_scale=1.0, standardize=True):
    """Surface-vs-scalar ablation of Level 2 (Gaussian-weighted energy per lag)."""
    u = np.linspace(-grid_max, grid_max, n_grid)
    Wu = np.exp(-0.5 * (u / weight_scale) ** 2)
    Wgrid = np.outer(Wu, Wu)
    Eo = _ecf_energy_profile(x_obs, lags, u, Wgrid, standardize)
    Es = _ecf_energy_profile(x_sim, lags, u, Wgrid, standardize)
    L = max(lags)
    num = den = 0.0
    for j in lags:
        wj = 1.0 - j / (L + 1)
        num += wj * (Eo[j] - Es[j]) ** 2
        den += wj
    return float(num / den)


def ecf_energy_prepare_observed(x_obs, lags=(1, 2, 3, 4, 5), grid_max=3.5,
                                n_grid=15, weight_scale=1.0, standardize=True):
    u = np.linspace(-grid_max, grid_max, n_grid)
    Wu = np.exp(-0.5 * (u / weight_scale) ** 2)
    Wgrid = np.outer(Wu, Wu)
    Eo = _ecf_energy_profile(x_obs, lags, u, Wgrid, standardize)
    L = max(lags)
    lag_w = {j: 1.0 - j / (L + 1) for j in lags}
    return {"u": u, "Wgrid": Wgrid, "lags": tuple(lags), "lag_w": lag_w,
            "E_obs": Eo, "standardize": standardize}


def ecf_energy_distance_to_prepared(prep, x_sim):
    Es = _ecf_energy_profile(x_sim, prep["lags"], prep["u"], prep["Wgrid"],
                             prep["standardize"])
    num = den = 0.0
    for j in prep["lags"]:
        wj = prep["lag_w"][j]
        num += wj * (prep["E_obs"][j] - Es[j]) ** 2
        den += wj
    return float(num / den)


if __name__ == "__main__":
    # Quick self-test: matched processes -> small distance; mismatched -> large.
    rng = np.random.default_rng(0)

    def _ar1(phi, n=1000, burn=500):
        e = rng.normal(size=n + burn)
        x = np.empty(n + burn)
        x[0] = e[0]
        for t in range(1, n + burn):
            x[t] = phi * x[t - 1] + e[t]
        return x[burn:]

    iid1, iid2 = rng.normal(size=1000), rng.normal(size=1000)
    a1, a2, a3 = _ar1(0.6), _ar1(0.6), _ar1(0.1)
    print("ECF  iid|iid :", round(ecf_dependence_distance(iid1, iid2), 5))
    print("ECF  AR6|AR6 :", round(ecf_dependence_distance(a1, a2), 5))
    print("ECF  iid|AR6 :", round(ecf_dependence_distance(iid1, a1), 5))
    print("L0   AR6|AR6 :", round(log_periodogram_distance(a1, a2), 5))
    print("L0   AR6|AR1 :", round(log_periodogram_distance(a1, a3), 5))

    # ------------------------------------------------------------------
    # COMPARATOR 1: auto distance covariance -- validation & behaviour
    # ------------------------------------------------------------------
    def _dcov2_brute(x, y, estimator="unbiased"):
        x = np.asarray(x, float); y = np.asarray(y, float); n = x.size
        a = np.abs(x[:, None] - x[None, :]); b = np.abs(y[:, None] - y[None, :])
        if estimator == "biased":
            A = a - a.mean(0)[None, :] - a.mean(1)[:, None] + a.mean()
            B = b - b.mean(0)[None, :] - b.mean(1)[:, None] + b.mean()
            return float((A * B).mean())
        def uc(m):
            rs = m.sum(1); cs = m.sum(0); tot = m.sum()
            M = m - rs[:, None] / (n - 2) - cs[None, :] / (n - 2) + tot / ((n - 1) * (n - 2))
            np.fill_diagonal(M, 0.0); return M
        return float(np.sum(uc(a) * uc(b)) / (n * (n - 3)))

    xx = rng.normal(size=400); yy = 0.7 * xx + rng.normal(size=400)
    for est in ("biased", "unbiased"):
        fast = _dcov2(xx, yy, estimator=est, block=128)
        fast_b = _dcov2(xx, yy, estimator=est, block=400)
        brute = _dcov2_brute(xx, yy, estimator=est)
        assert abs(fast - brute) < 1e-9 and abs(fast - fast_b) < 1e-12, (est, fast, brute)
        print(f"dCov2 {est:8s} fast={fast:.6e} brute={brute:.6e}  OK")

    def _arch1(n=4000, burn=1000, w=0.2, alpha=0.8):
        e = rng.normal(size=n + burn); x = np.empty(n + burn)
        for t in range(n + burn):
            s2 = w + alpha * (x[t - 1] ** 2 if t > 0 else 0.0)
            x[t] = np.sqrt(s2) * e[t]
        return x[burn:]
    v_iid = auto_dcov_profile(rng.normal(size=3000), lags=(1,))[0]
    v_ar = auto_dcov_profile(_ar1(0.6, n=3000), lags=(1,))[0]
    arch = _arch1(); acf1 = sample_acf(arch, max_lag=1)[1]
    v_arch = auto_dcov_profile(arch, lags=(1,))[0]
    print(f"V(1) iid={v_iid:+.5f}  AR(.6)={v_ar:+.5f}  ARCH(white,ACF1={acf1:+.3f})={v_arch:+.5f}")
    assert v_ar > 10 * abs(v_iid) and abs(acf1) < 0.08 and v_arch > 5 * abs(v_iid)

    b1, b2, b3 = _ar1(0.6, 1500), _ar1(0.6, 1500), _ar1(0.1, 1500)
    d_m = auto_dcov_distance(b1, b2); d_x = auto_dcov_distance(b1, b3)
    d_i = auto_dcov_distance(b1, rng.normal(size=1500))
    print(f"auto-dCov  AR6|AR6={d_m:.3e}  AR6|AR1={d_x:.3e}  AR6|iid={d_i:.3e}")
    assert d_m < d_x < d_i
    prep = auto_dcov_prepare_observed(b1)
    assert abs(auto_dcov_distance_to_prepared(prep, b3) - d_x) < 1e-12
    print("auto-dCov: all assertions passed.")

    # ------------------------------------------------------------------
    # COMPARATOR 2: Wasserstein on delay reconstruction -- validation
    # ------------------------------------------------------------------
    # 1-D exact solver must equal scipy's 1-D Wasserstein.
    try:
        from scipy.stats import wasserstein_distance as _w1d
        s1 = rng.normal(size=300); s2 = 0.5 + rng.normal(size=300)
        Z1 = s1[:, None]; Z2 = s2[:, None]
        ex = _wasserstein_exact(Z1, Z2, p=1)
        ref = _w1d(s1, s2)
        assert abs(ex - ref) < 1e-9, (ex, ref)
        print(f"W1 exact(k=1)={ex:.5f}  scipy={ref:.5f}  OK")
        _HAVE_SCIPY = True
    except ImportError:
        _HAVE_SCIPY = False
        print("scipy not present: skipping exact-solver checks (sliced still validated).")

    # THE key demonstration: marginal (k=1) is blind to dependence, embedding is not.
    # Standardised AR(.6) and standardised iid share the same marginal N(0,1),
    # so W(k=1) ~ 0 between them, but the delay embedding (k>=2) separates them.
    ar_s = _ar1(0.6, 4000); iid_s = rng.normal(size=4000)
    for solver in (["sliced", "exact"] if _HAVE_SCIPY else ["sliced"]):
        w_k1 = wasserstein_delay_distance(ar_s, iid_s, k=1, solver=solver)
        w_k3 = wasserstein_delay_distance(ar_s, iid_s, k=3, solver=solver)
        w_match = wasserstein_delay_distance(ar_s, _ar1(0.6, 4000), k=3, solver=solver)
        print(f"Wass[{solver:6s}]  AR|iid k=1={w_k1:.4f}  k=3={w_k3:.4f}  "
              f"AR|AR k=3={w_match:.4f}")
        assert w_k3 > 3 * w_k1, "embedding must reveal dependence the marginal hides"
        assert w_match < w_k3, "matched must be closer than mismatched"

    # prepared form matches direct call (sliced, default).
    prep_w = wasserstein_prepare_observed(ar_s, k=3, solver="sliced")
    direct = wasserstein_delay_distance(ar_s, iid_s, k=3, solver="sliced")
    assert abs(wasserstein_distance_to_prepared(prep_w, iid_s) - direct) < 1e-12
    print("Wasserstein-delay: all assertions passed.")

    # ------------------------------------------------------------------
    # DIAGNOSTIC: L2-energy ablation -- ordering + prepared-form match
    # ------------------------------------------------------------------
    e_m = ecf_energy_distance(b1, b2); e_x = ecf_energy_distance(b1, b3)
    e_i = ecf_energy_distance(b1, rng.normal(size=1500))
    print(f"L2-energy  AR6|AR6={e_m:.3e}  AR6|AR1={e_x:.3e}  AR6|iid={e_i:.3e}")
    assert e_m < e_x and e_m < e_i
    prep_e = ecf_energy_prepare_observed(b1)
    assert abs(ecf_energy_distance_to_prepared(prep_e, b3) - e_x) < 1e-12
    print("L2-energy: assertions passed.")