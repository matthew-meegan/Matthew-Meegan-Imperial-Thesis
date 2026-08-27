from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


PARAMETER_NAMES = ("pi", "phi", "sigma_eta")


@dataclass(frozen=True)
class SVParameters:
    pi: float
    phi: float
    sigma_eta: float

    @classmethod
    def from_array(cls, theta: np.ndarray) -> "SVParameters":
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (3,):
            raise ValueError(f"Expected theta with shape (3,), got {theta.shape}")
        return cls(float(theta[0]), float(theta[1]), float(theta[2]))

    def as_array(self) -> np.ndarray:
        return np.asarray([self.pi, self.phi, self.sigma_eta], dtype=float)

    @property
    def stationary_mean(self) -> float:
        return self.pi / (1.0 - self.phi)

    @property
    def stationary_variance(self) -> float:
        return self.sigma_eta ** 2 / (1.0 - self.phi ** 2)


def validate_sv_parameters(theta: np.ndarray) -> None:
    p = SVParameters.from_array(theta)
    if not np.isfinite(p.as_array()).all():
        raise ValueError("SV parameters must be finite")
    if not 0.0 < p.phi < 1.0:
        raise ValueError("phi must lie in (0, 1)")
    if p.sigma_eta <= 0.0:
        raise ValueError("sigma_eta must be positive")


def simulate_sv(theta: np.ndarray, T: int, rng: np.random.Generator,
                burn_in: int = 1500, return_latent: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Simulate the Gaussian stochastic-volatility model.

    y_t = exp(h_t/2) eps_t
    h_t = pi + phi h_{t-1} + sigma_eta eta_t

    The initial state is stationary. A burn-in is retained as an additional guard
    and to match the thesis simulation conventions.
    """
    validate_sv_parameters(theta)
    p = SVParameters.from_array(theta)
    n = int(T) + int(burn_in)
    h = np.empty(n, dtype=float)
    y = np.empty(n, dtype=float)
    h[0] = rng.normal(p.stationary_mean, math.sqrt(p.stationary_variance))
    y[0] = math.exp(np.clip(h[0], -40.0, 40.0) / 2.0) * rng.normal()
    eta = rng.normal(size=n)
    eps = rng.normal(size=n)
    for t in range(1, n):
        h[t] = p.pi + p.phi * h[t - 1] + p.sigma_eta * eta[t]
        y[t] = math.exp(np.clip(h[t], -40.0, 40.0) / 2.0) * eps[t]
    y_out = y[burn_in:]
    h_out = h[burn_in:]
    return (y_out, h_out) if return_latent else y_out


def simulate_bilinear(b: float, T: int, rng: np.random.Generator, burn_in: int = 700) -> np.ndarray:
    n = T + burn_in
    e = rng.normal(size=n)
    x = np.zeros(n)
    x[:2] = e[:2]
    for t in range(2, n):
        x[t] = e[t] + float(b) * x[t - 2] * e[t - 1]
    return x[burn_in:]


def simulate_garch_alpha(alpha: float, T: int, rng: np.random.Generator,
                         beta: float = 0.85, burn_in: int = 1200) -> np.ndarray:
    alpha = float(alpha)
    omega = 1.0 - alpha - beta
    if omega <= 0:
        raise ValueError("alpha + beta must be below one")
    n = T + burn_in
    x = np.zeros(n)
    h = np.ones(n)
    eps = rng.normal(size=n)
    for t in range(1, n):
        h[t] = max(omega + alpha * x[t - 1] ** 2 + beta * h[t - 1], 1e-12)
        x[t] = math.sqrt(h[t]) * eps[t]
    return x[burn_in:]
