from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm


class ScalarPrior:
    name: str

    def sample(self, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
        raise NotImplementedError

    def logpdf_theta(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_z(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def from_z(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_abs_det_jacobian(self, z: np.ndarray) -> np.ndarray:
        """log |d theta / d z|."""
        raise NotImplementedError

    def logpdf_z(self, z: np.ndarray) -> np.ndarray:
        theta = self.from_z(z)
        return self.logpdf_theta(theta) + self.log_abs_det_jacobian(z)


@dataclass(frozen=True)
class NormalPrior(ScalarPrior):
    name: str
    mean: float
    sd: float

    def sample(self, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
        return rng.normal(self.mean, self.sd, size=size)

    def logpdf_theta(self, theta: np.ndarray) -> np.ndarray:
        return norm.logpdf(theta, loc=self.mean, scale=self.sd)

    def to_z(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(theta, dtype=float)

    def from_z(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float)

    def log_abs_det_jacobian(self, z: np.ndarray) -> np.ndarray:
        return np.zeros_like(np.asarray(z, dtype=float))


@dataclass(frozen=True)
class UniformPrior(ScalarPrior):
    name: str
    low: float
    high: float
    clip: float = 1e-12

    def sample(self, rng: np.random.Generator, size: int | None = None) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=size)

    def logpdf_theta(self, theta: np.ndarray) -> np.ndarray:
        t = np.asarray(theta, dtype=float)
        inside = (t >= self.low) & (t <= self.high)
        out = np.full_like(t, -np.inf, dtype=float)
        out[inside] = -np.log(self.high - self.low)
        return out

    def to_z(self, theta: np.ndarray) -> np.ndarray:
        s = (np.asarray(theta, dtype=float) - self.low) / (self.high - self.low)
        s = np.clip(s, self.clip, 1.0 - self.clip)
        return logit(s)

    def from_z(self, z: np.ndarray) -> np.ndarray:
        return self.low + (self.high - self.low) * expit(np.asarray(z, dtype=float))

    def log_abs_det_jacobian(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        # log((high-low) * sigmoid(z) * (1-sigmoid(z))) in stable form.
        return np.log(self.high - self.low) - np.logaddexp(0.0, -z) - np.logaddexp(0.0, z)


class JointPrior:
    def __init__(self, priors: Sequence[ScalarPrior]):
        self.priors = tuple(priors)
        self.names = tuple(p.name for p in self.priors)
        self.dim = len(self.priors)

    def sample(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        cols = [np.asarray(p.sample(rng, size=size), dtype=float) for p in self.priors]
        return np.column_stack(cols)

    def to_z(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        one = theta.ndim == 1
        if one:
            theta = theta[None, :]
        z = np.column_stack([p.to_z(theta[:, j]) for j, p in enumerate(self.priors)])
        return z[0] if one else z

    def from_z(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        one = z.ndim == 1
        if one:
            z = z[None, :]
        theta = np.column_stack([p.from_z(z[:, j]) for j, p in enumerate(self.priors)])
        return theta[0] if one else theta

    def logpdf_theta(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        one = theta.ndim == 1
        if one:
            theta = theta[None, :]
        out = np.zeros(theta.shape[0])
        for j, p in enumerate(self.priors):
            out += p.logpdf_theta(theta[:, j])
        return out[0] if one else out

    def logpdf_z(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        one = z.ndim == 1
        if one:
            z = z[None, :]
        out = np.zeros(z.shape[0])
        for j, p in enumerate(self.priors):
            out += p.logpdf_z(z[:, j])
        return out[0] if one else out


def prior_from_config(config: dict) -> JointPrior:
    items: list[ScalarPrior] = []
    for name in ("pi", "phi", "sigma_eta"):
        spec = config["prior"][name]
        if spec["type"] == "normal":
            items.append(NormalPrior(name=name, mean=float(spec["mean"]), sd=float(spec["sd"])))
        elif spec["type"] == "uniform":
            items.append(UniformPrior(name=name, low=float(spec["low"]), high=float(spec["high"])))
        else:
            raise ValueError(f"Unsupported prior type for {name}: {spec['type']}")
    return JointPrior(items)
