"""Two-anchor thermal prediction with a temperature basis and a shared coefficient head."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .curve_model import NOISE_FLOOR, features


@dataclass(frozen=True)
class TemperatureBasis:
    knots: np.ndarray
    transform: np.ndarray
    absolute: bool

    @property
    def rank(self):
        return self.transform.shape[1]

    def _raw(self, temperature, anchor):
        t = np.asarray(temperature, dtype=float)
        a = np.asarray(anchor, dtype=float)
        u = np.log(t / a)

        def smooth(change):
            width = 0.055
            return width * (np.logaddexp(0, (u - change) / width) - np.logaddexp(0, -change / width))

        terms = [u, u / (1 + np.abs(u) / 0.25), smooth(self.knots[1]), smooth(self.knots[2])]
        if self.absolute:
            # The maximum of r^3 / (1 + 3*r^4) lies at r=1. Add u to
            # remove the high-temperature -log(T) slope of the peak term.
            ln_r = np.log(t / 70.0)
            ln_r1 = np.log(a / 70.0)
            peak = 4 * u - (np.logaddexp(0, np.log(3.0) + 4 * ln_r)
                            - np.logaddexp(0, np.log(3.0) + 4 * ln_r1))
            onset = t / 500 * np.exp(-1392.5 / t) - a / 500 * np.exp(-1392.5 / a)
            terms.extend([peak, onset])
        else:
            terms.extend([smooth(self.knots[0]), smooth(self.knots[3])])
        return np.stack(terms, axis=-1)

    def __call__(self, temperature, anchor):
        return self._raw(temperature, anchor) @ self.transform

    @classmethod
    def fit(cls, t, anchor, valid, absolute):
        u = np.log(t / anchor[:, None])
        knots = np.quantile(u[valid], [0.15, 0.35, 0.65, 0.85])
        raw = cls(knots, np.eye(6), absolute)._raw(t, anchor[:, None])
        weight = valid / valid.sum(axis=1, keepdims=True)
        phi = (raw * np.sqrt(weight)[..., None]).reshape(-1, raw.shape[-1])
        cov = phi.T @ phi / len(t)
        values, axes = np.linalg.eigh(cov)
        transform = axes / np.sqrt(np.maximum(values, 2e-4))
        return cls(knots, transform, absolute)


def context(x, support, measured, noise, electric=None, use_cold_value=True):
    """Use the cold observation exactly once to estimate the curve coefficients."""
    gap = np.log(support[:, 1] / support[:, 0])
    delta = measured[:, 1] - measured[:, 0]
    var = np.maximum(noise, NOISE_FLOOR) ** 2
    # Unit-scale slope prior. Close or uncertain supports carry less slope information.
    reliability = gap ** 2 / (gap ** 2 + var.sum(axis=1))
    slope = delta * gap / (gap ** 2 + var.sum(axis=1))
    if not use_cold_value:
        slope = np.zeros_like(slope)
        delta = np.zeros_like(delta)
    data = np.column_stack([x, np.clip(slope, -7, 7), reliability, delta])
    if electric is not None:
        data = np.column_stack([data, electric])
    return data


def update_gaussian(mean, covariance, h, y, noise, anchor_noise):
    """Condition on new differences; the shared reference error enters once."""
    if h.shape[-2] == 0:
        return mean, covariance
    ch = covariance @ h.swapaxes(-1, -2)
    system = h @ ch + anchor_noise[..., None, None] ** 2
    diagonal = np.arange(h.shape[-2])
    system[..., diagonal, diagonal] += np.maximum(noise, NOISE_FLOOR) ** 2
    weights = np.linalg.solve(system, ch.swapaxes(-1, -2)).swapaxes(-1, -2)
    mean = mean + (weights @ (y[..., None] - h @ mean[..., None]))[..., 0]
    covariance = covariance - weights @ ch.swapaxes(-1, -2)
    return mean, 0.5 * (covariance + covariance.swapaxes(-1, -2))


@dataclass
class TransportV23:
    basis: TemperatureBasis
    center: np.ndarray
    scale: np.ndarray
    weights: dict
    rank: int = 0
    cold_electric: bool = False
    tree: object = None
    tree_weight: float = 0
    interval: tuple = (1.645, 1.645)
    use_cold_value: bool = True

    def prior(self, data):
        z = np.clip((data - self.center) / self.scale, -10, 10)
        x = z
        for i in (0, 2):
            x = x @ self.weights[f"{i}.weight"].T + self.weights[f"{i}.bias"]
            x *= ndtr(x)
        x = x @ self.weights["4.weight"].T + self.weights["4.bias"]
        n = self.basis.rank
        mean = x[:, :n]
        if self.tree is not None and self.tree_weight:
            mean = (1 - self.tree_weight) * mean + self.tree_weight * self.tree.predict(z)
        spread = 0.008 + 0.18 * np.logaddexp(0, np.clip(x[:, n:2*n], -8, 5))
        cov = np.eye(n)[None] * spread[:, :, None] ** 2
        if self.rank:
            low = 0.15 * np.tanh(x[:, 2*n:].reshape(-1, n, self.rank))
            cov += low @ low.swapaxes(1, 2)
        return mean, cov

    def condition(self, x, support, measured, noise, extra_t, extra_log, extra_sd, electric=None):
        if self.cold_electric and electric is None:
            electric = np.zeros((len(x), 6))
        mean, cov = self.prior(context(
            x, support, measured, noise, electric if self.cold_electric else None, self.use_cold_value,
        ))
        h = self.basis(extra_t, support[:, 1, None])
        return update_gaussian(mean, cov, h, extra_log - measured[:, 1, None], extra_sd, noise[:, 1])

    def log_predict(self, x, support, measured, noise, query, extra_t=None, extra_log=None,
                    extra_sd=None, electric=None):
        if extra_t is None:
            extra_t = extra_log = extra_sd = np.zeros((len(x), 0))
        mean, cov = self.condition(x, support, measured, noise, extra_t, extra_log, extra_sd, electric)
        b = self.basis(query, support[:, 1, None])
        log_curve = measured[:, 1, None] + (b @ mean[..., None])[..., 0]
        spread = np.sqrt(np.maximum(np.sum((b @ cov) * b, axis=-1), 0) + noise.mean(axis=1, keepdims=True) ** 2)
        return log_curve, spread

    def predict(self, support_t, support_value, query, property_type, chemistry=None, *,
                support_log_sd=(0.05, 0.05), probes=(), candidate_temperatures=None, cold_electric=None):
        """Temperature in kelvin. Property is W/(m K) or mm^2/s."""
        support = np.asarray(support_t, dtype=float)
        measured = np.asarray(support_value, dtype=float)
        noise = np.asarray(support_log_sd, dtype=float)
        q = np.asarray(query, dtype=float)
        if property_type not in ("alpha", "kappa"):
            raise ValueError("property_type must be alpha or kappa")
        if (support.shape != (2,) or measured.shape != (2,) or noise.shape != (2,)
                or not np.isfinite(np.r_[support, measured, noise]).all()
                or not (0 < support[0] < support[1] and measured.min() > 0 and noise.min() >= 0)):
            raise ValueError("invalid low-temperature supports")
        if q.ndim != 1 or not len(q) or not np.all(np.isfinite(q) & (q >= support[1])):
            raise ValueError("query temperatures must be finite and at or above T1")
        chem = np.zeros(23) if chemistry is None else np.asarray(chemistry, dtype=float)
        if chem.shape != (23,) or not np.all(np.isfinite(chem)):
            raise ValueError("chemistry must contain 23 finite features")
        obs = np.asarray(probes, dtype=float).reshape(-1, 3)
        if (not np.isfinite(obs).all() or np.any(obs[:, 0] <= support[1]) or np.any(obs[:, 1] <= 0)
                or np.any(obs[:, 2] < 0) or len(set(obs[:, 0])) != len(obs)):
            raise ValueError("invalid or duplicate probe")
        electric = np.asarray(cold_electric, dtype=float) if cold_electric is not None else None
        if electric is not None and (electric.shape != (6,) or not np.all(np.isfinite(electric))):
            raise ValueError("cold_electric must contain six vetted support features")
        if electric is not None and not self.cold_electric:
            raise ValueError("this checkpoint expects thermal-only inputs")
        x = features(support[:1], support[1:], np.log(measured[1:]), np.array([property_type == "alpha"]), chem[None, :])
        mean, sd = self.log_predict(
            x, support[None, :], np.log(measured[None, :]), np.maximum(noise, NOISE_FLOOR)[None, :], q[None, :],
            obs[None, :, 0], np.log(obs[None, :, 1]), obs[None, :, 2],
            electric[None, :] if electric is not None else None,
        )
        mean, sd = mean[0], sd[0]
        result = {"prediction": np.exp(mean), "log_sd": sd}
        for key, multiplier in zip(("point", "curve"), self.interval):
            result[key + "_lower"] = np.exp(mean - multiplier * sd)
            result[key + "_upper"] = np.exp(mean + multiplier * sd)
        for name, val in result.items():
            val[q == support[1]] = 0 if name == "log_sd" else measured[1]
        result["probe_temperature"] = None
        if candidate_temperatures is not None:
            grid = np.unique(np.asarray(candidate_temperatures, dtype=float))
            if not np.all(np.isfinite(grid) & (grid > support[1])):
                raise ValueError("candidate temperatures must be finite and above T1")
            grid = grid[~np.isin(grid, obs[:, 0])]
            if len(grid):
                result["probe_temperature"] = float(grid[round(0.80 * (len(grid) - 1))])
        return result


def choose_variance_probes(model, x, support, measured, noise, query, valid, tail):
    prior = context(x, support, measured, noise, np.zeros((len(x), 6)) if model.cold_electric else None,
                    model.use_cold_value)
    _, cov = model.prior(prior)
    b = model.basis(query, support[:, 1, None])
    cov_b = b @ cov
    gram = cov_b @ b.swapaxes(1, 2)
    noise_var = noise.mean(axis=1)**2 + noise[:, 1]**2
    score = ((gram**2 * tail[:, :, None]).sum(axis=1) / tail.sum(axis=1, keepdims=True)
             / (np.diagonal(gram, axis1=1, axis2=2) + noise_var[:, None]))
    return np.argmax(np.where(valid, score, -np.inf), axis=1)

