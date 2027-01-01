"""Anchored Gaussian curve regression for thermal conductivity and diffusivity."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import ndtr

Property = Literal["kappa", "alpha"]
NOISE_FLOOR = 0.005


def _design(u: np.ndarray, knots: np.ndarray, width: float) -> np.ndarray:
    """Callaway-like decline, saturation, and smooth changes of slope."""
    rise = lambda c: width * (
        np.logaddexp(0.0, (u - c) / width) - np.logaddexp(0.0, -c / width)
    )
    return np.stack(
        [-u, u / (1.0 + np.abs(u) / 0.25), rise(knots[2]), rise(knots[4])]
        + [rise(c) for c in knots],
        axis=-1,
    )


@dataclass(frozen=True)
class CurveBasis:
    knots: np.ndarray
    width: float
    rotation: np.ndarray

    @property
    def rank(self) -> int:
        return self.rotation.shape[1]

    def __call__(self, temperature: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        return _design(np.log(np.asarray(temperature) / anchor), self.knots, self.width) @ self.rotation

    @classmethod
    def fit(
        cls, temperatures: np.ndarray, anchor: np.ndarray, delta: np.ndarray,
        mask: np.ndarray, rank: int = 8,
    ) -> "CurveBasis":
        if rank not in (4, 6, 8):
            raise ValueError("rank must be 4, 6, or 8")
        u = np.log(temperatures / anchor[:, None])
        knots = np.quantile(u[mask], [0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92])
        width = 0.035
        design = _design(u, knots, width)
        # Work in a curve-weighted geometry. Each retained direction has unit
        # average squared magnitude in the training temperature distribution.
        count = mask.sum(axis=1)
        flat = (design * (mask / count[:, None])[:, :, None] ** 0.5).reshape(-1, design.shape[-1])
        _, singular, vt = np.linalg.svd(flat, full_matrices=False)
        physical = np.zeros((design.shape[-1], 4))
        _, values, vectors = np.linalg.svd(flat[:, :4], full_matrices=False)
        physical[:4] = (vectors.T / values) * np.sqrt(len(anchor))
        if rank == 4:
            return cls(knots, width, physical)
        independent = vt[singular > singular[0] * 1e-8].T
        whitening = (independent / singular[:independent.shape[1]]) * np.sqrt(len(anchor))
        overlap = (flat @ physical).T @ (flat @ whitening) / len(anchor)
        _, _, null_vt = np.linalg.svd(overlap, full_matrices=True)
        residual = whitening @ null_vt[4:].T
        if residual.shape[1] < rank - 4:
            raise ValueError("training temperatures do not identify the requested residual basis")
        all_directions = np.column_stack((physical, residual))
        phi = design @ all_directions
        coefs = curve_coefficients(phi, delta, mask, ridge=0.025)
        _, _, residual_vt = np.linalg.svd(coefs[:, 4:], full_matrices=False)
        return cls(knots, width, np.column_stack((physical, residual @ residual_vt[:rank - 4].T)))


def curve_coefficients(phi: np.ndarray, delta: np.ndarray, mask: np.ndarray, ridge: float) -> np.ndarray:
    weighted = phi * (mask / mask.sum(axis=1, keepdims=True))[..., None]
    lhs = phi.swapaxes(1, 2) @ weighted + ridge * np.eye(phi.shape[-1])
    rhs = weighted.swapaxes(1, 2) @ delta[..., None]
    return np.linalg.solve(lhs, rhs)[..., 0]


def features(
    t0: np.ndarray, t1: np.ndarray, anchor_log: np.ndarray, is_alpha: np.ndarray, chemistry: np.ndarray,
) -> np.ndarray:
    return np.column_stack((np.log(t1 / 300.0), np.log(t1 / t0), anchor_log, is_alpha, chemistry))


def condition(
    mean: np.ndarray, variance: np.ndarray, h: np.ndarray, observed: np.ndarray,
    noise: np.ndarray, anchor_noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Condition on log differences to the same noisy reference measurement."""
    ph = variance[..., None] * h.swapaxes(-1, -2)
    observation_cov = h @ ph + anchor_noise[..., None, None] ** 2
    diagonal = np.arange(h.shape[-2])
    observation_cov[..., diagonal, diagonal] += np.maximum(noise, NOISE_FLOOR) ** 2
    gain = np.linalg.solve(observation_cov, ph.swapaxes(-1, -2)).swapaxes(-1, -2)
    residual = observed - (h @ mean[..., None])[..., 0]
    post_mean = mean + (gain @ residual[..., None])[..., 0]
    post_cov = np.eye(mean.shape[-1]) * variance[..., None] - gain @ ph.swapaxes(-1, -2)
    return post_mean, 0.5 * (post_cov + post_cov.swapaxes(-1, -2))


@dataclass
class CurveModel:
    basis: CurveBasis
    center: np.ndarray
    scale: np.ndarray
    prior: str
    weights: dict
    noise_multiplier: np.ndarray
    interval: tuple[float, float] = (1.645, 1.645)

    def coefficient_prior(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip((x - self.center) / self.scale, -8.0, 8.0)
        if self.prior == "neural":
            for i in (0, 2):
                x = x @ self.weights[f"net.{i}.weight"].T + self.weights[f"net.{i}.bias"]
                x = x * ndtr(x)
            x = x @ self.weights["net.4.weight"].T + self.weights["net.4.bias"]
            mean, spread = np.split(x, 2, axis=1)
            var = (0.005 + 0.25 * np.logaddexp(0.0, np.clip(spread, -8.0, 5.0))) ** 2
            return mean, var
        if self.prior == "tree":
            mean = self.weights["predictor"].predict(x)
        else:
            mean = np.column_stack((np.ones(len(x)), x)) @ self.weights["coef"]
        return mean, np.broadcast_to(self.weights["variance"], mean.shape)

    def predict_batch(
        self, x: np.ndarray, anchor: np.ndarray, anchor_log: np.ndarray,
        observed_t: np.ndarray, observed_log: np.ndarray, observed_sd: np.ndarray,
        anchor_sd: np.ndarray, query: np.ndarray, query_sd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mean, var = self.coefficient_prior(x)
        h = self.basis(observed_t, anchor[:, None])
        phi = self.basis(query, anchor[:, None])
        noise_scale = self.noise_multiplier[x[:, 3].astype(int)]
        mean, cov = condition(
            mean, var, h, observed_log - anchor_log[:, None],
            observed_sd * noise_scale[:, None], anchor_sd * noise_scale,
        )
        log_center = anchor_log[:, None] + (phi @ mean[:, :, None])[..., 0]
        variance = np.sum((phi @ cov) * phi, axis=-1)
        log_sd = np.sqrt(np.maximum(variance, 0.0) + (query_sd * noise_scale[:, None]) ** 2)
        return log_center, log_sd

    def predict(
        self, support_t: tuple[float, float], support_value: tuple[float, float],
        temperatures: np.ndarray, property_type: Property, chemistry: np.ndarray | None = None,
        *, support_log_sd: tuple[float, float] = (0.05, 0.05),
        probes: tuple[tuple[float, float, float], ...] = (),
        candidate_temperatures: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float | None]:
        """Predict W/(m·K) or mm²/s given Kelvin temperatures and (K, value, log-SD) probes.

        Intervals describe a future observation. At the original reference the
        reported value and bounds are fixed to the already observed value.
        """
        t0, t1 = map(float, support_t)
        p0, p1 = map(float, support_value)
        q = np.asarray(temperatures, dtype=float)
        sd0, sd1 = map(float, support_log_sd)
        if property_type not in ("alpha", "kappa"):
            raise ValueError("property_type must be 'alpha' or 'kappa'")
        if not np.all(np.isfinite([t0, t1, p0, p1, sd0, sd1])) or not (
            0 < t0 < t1 and min(p0, p1) > 0 and min(sd0, sd1) >= 0
        ):
            raise ValueError("supports must be finite, positive, and strictly increasing in temperature")
        if q.ndim != 1 or not len(q) or not np.all(np.isfinite(q) & (q >= t1)):
            raise ValueError("query temperatures must be a finite vector at or above T1")
        obs = np.array(((t0, p0, sd0), *probes), dtype=float)
        if (not np.isfinite(obs).all() or np.any(obs[:, 1] <= 0) or np.any(obs[:, 2] < 0)
                or np.any(obs[1:, 0] <= t1) or len(np.unique(obs[:, 0])) != len(obs)):
            raise ValueError("probes must have unique temperatures above T1, positive values and nonnegative noise")
        chem = np.zeros(self.center.size - 4) if chemistry is None else np.asarray(chemistry, dtype=float)
        if chem.shape != (self.center.size - 4,) or not np.isfinite(chem).all():
            raise ValueError("chemistry must be a finite vector of training feature length")
        alpha = int(property_type == "alpha")
        x = features(np.array([t0]), np.array([t1]), np.log([p1]), np.array([alpha]), chem[None])
        query_noise = np.full((1, len(q)), max(sd0, sd1, NOISE_FLOOR))
        log_mean, log_sd = self.predict_batch(
            x, np.array([t1]), np.log([p1]), obs[None, :, 0], np.log(obs[None, :, 1]),
            obs[None, :, 2], np.array([sd1]), q[None, :], query_noise,
        )
        point, curve = self.interval
        result = {"prediction": np.exp(log_mean[0]), "log_sd": log_sd[0],
                  "point_lower": np.exp(log_mean[0] - point * log_sd[0]),
                  "point_upper": np.exp(log_mean[0] + point * log_sd[0]),
                  "curve_lower": np.exp(log_mean[0] - curve * log_sd[0]),
                  "curve_upper": np.exp(log_mean[0] + curve * log_sd[0])}
        for name, values in result.items():
            values[q == t1] = 0.0 if name == "log_sd" else p1
        result["probe_temperature"] = None
        if candidate_temperatures is not None:
            grid = np.unique(np.asarray(candidate_temperatures, dtype=float))
            if not np.all(np.isfinite(grid) & (grid > t1)):
                raise ValueError("candidate temperatures must be finite and above T1")
            grid = grid[~np.isin(grid, obs[:, 0])]
            if len(grid):
                available_scales = self.noise_multiplier[alpha]
                h = self.basis(obs[:, 0], t1)
                c = self.basis(grid, t1)
                tail = self.basis(np.sort(q)[-max(1, len(q) // 5):], t1)
                scores = probe_scores(
                    h, c, tail, self.coefficient_prior(x)[1][0],
                    obs[:, 2] * available_scales, sd1 * available_scales,
                    query_noise[0, 0] * available_scales,
                )
                result["probe_temperature"] = float(grid[int(np.argmax(scores))])
        return result


def probe_scores(
    observed: np.ndarray, candidates: np.ndarray, target: np.ndarray, variance: np.ndarray,
    observed_sd: np.ndarray, anchor_sd: float, probe_sd: float,
) -> np.ndarray:
    """Expected latent tail variance reduction, accounting for the shared anchor error."""
    observation_cov = (observed * variance) @ observed.T + anchor_sd ** 2
    observation_cov += np.diag(np.maximum(observed_sd, NOISE_FLOOR) ** 2)
    cross = (observed * variance) @ candidates.T + anchor_sd ** 2
    solved = np.linalg.solve(observation_cov, cross)
    conditional_cov = (target * variance) @ (candidates.T - observed.T @ solved)
    conditional_var = candidates ** 2 @ variance + probe_sd ** 2 + anchor_sd ** 2 - np.sum(cross * solved, axis=0)
    return np.mean(conditional_cov ** 2, axis=0) / np.maximum(conditional_var, NOISE_FLOOR ** 2)

