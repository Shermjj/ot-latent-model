from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np

from .geometry import orthonormalize


def _polynomial_exponents(intrinsic_dim: int, degree: int) -> np.ndarray:
    exponents = [powers for powers in product(range(degree + 1), repeat=intrinsic_dim) if sum(powers) <= degree]
    exponents.sort(key=lambda powers: (sum(powers), powers))
    return np.asarray(exponents, dtype=int)


def _polynomial_design(coordinates: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    return np.prod(coordinates[:, None, :] ** exponents[None, :, :], axis=2)


def _weighted_least_squares(design: np.ndarray, targets: np.ndarray, weights: np.ndarray, ridge: float) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.max(weights)
    root = np.sqrt(weights)
    left = np.asarray(design, dtype=np.float64) * root[:, None]
    right = np.asarray(targets, dtype=np.float64) * root[:, None]
    if ridge > 0:
        penalty = np.eye(left.shape[1])
        penalty[0, 0] = 0.0
        left = np.vstack([left, np.sqrt(ridge) * penalty])
        right = np.vstack([right, np.zeros((left.shape[1], right.shape[1]))])
    coefficients, *_ = np.linalg.lstsq(left, right, rcond=None)
    return coefficients


def _weighted_principal_basis(
    points: np.ndarray, center: np.ndarray, weights: np.ndarray, intrinsic_dim: int
) -> np.ndarray:
    residuals = points - center[None]
    matrix = residuals * np.sqrt(weights / np.max(weights))[:, None]
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    return orthonormalize(vt[:intrinsic_dim].T)


@dataclass(frozen=True)
class MMLSConfig:
    degree: int = 2
    bandwidth: float | None = None
    bandwidth_scale: float = 1.5
    ridge: float = 1e-08
    tolerance: float = 1e-06
    max_iterations: int = 30
    coordinate_relaxation: float = 1.0

    def __post_init__(self) -> None:
        if self.degree < 1:
            raise ValueError("degree must be at least one")
        if self.bandwidth is not None and self.bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        if self.bandwidth_scale <= 0:
            raise ValueError("bandwidth_scale must be positive")
        if self.ridge < 0:
            raise ValueError("ridge must be non-negative")
        if self.tolerance <= 0 or self.max_iterations < 1:
            raise ValueError("invalid MMLS convergence controls")
        if not 0 < self.coordinate_relaxation <= 1:
            raise ValueError("coordinate_relaxation must be in (0, 1]")


@dataclass(frozen=True)
class MMLSProjection:
    point: np.ndarray
    tangent_basis: np.ndarray
    iterations: int
    converged: bool
    effective_neighbors: float


class MMLSProjector:
    def __init__(
        self, points: np.ndarray, intrinsic_dim: int, config: MMLSConfig | None = None, anchor: np.ndarray | None = None
    ) -> None:
        self.points = np.asarray(points, dtype=np.float64)
        if self.points.ndim != 2:
            raise ValueError("points must have shape [n, d]")
        self.intrinsic_dim = int(intrinsic_dim)
        self.ambient_dim = int(self.points.shape[1])
        if not 1 <= self.intrinsic_dim < self.ambient_dim:
            raise ValueError("intrinsic_dim must be in {1, ..., d-1}")
        self.config = config or MMLSConfig()
        self.exponents = _polynomial_exponents(self.intrinsic_dim, self.config.degree)
        if len(self.points) < len(self.exponents) + 1:
            raise ValueError("too few observations for the requested MMLS degree")
        reference = np.asarray(anchor, dtype=np.float64) if anchor is not None else self.points.mean(axis=0)
        self.bandwidth = (
            float(self.config.bandwidth) if self.config.bandwidth is not None else self._automatic_bandwidth(reference)
        )

    def _automatic_bandwidth(self, reference: np.ndarray) -> float:
        distances = np.sort(np.linalg.norm(self.points - reference[None], axis=1))
        positive = distances[distances > 1e-12]
        if len(positive) == 0:
            raise ValueError("cannot estimate bandwidth from coincident points")
        terms = comb(self.intrinsic_dim + self.config.degree, self.config.degree)
        index = min(len(positive), max(2 * terms, self.intrinsic_dim + 3)) - 1
        return max(float(positive[index]) * self.config.bandwidth_scale, 1e-08)

    def _weights(self, center):
        distance = np.linalg.norm(self.points - center, axis=1)
        log_weights = -0.5 * (distance / self.bandwidth) ** 2
        return (np.exp(log_weights - log_weights.max()), self.bandwidth)

    @staticmethod
    def _effective_neighbors(weights: np.ndarray) -> float:
        return float(np.sum(weights) ** 2 / np.sum(weights * weights))

    def _local_coordinates(
        self, query: np.ndarray, initial_basis: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, int, bool, np.ndarray]:
        weights, bandwidth = self._weights(query)
        normalized = weights / np.sum(weights)
        mean = np.sum(self.points * normalized[:, None], axis=0)
        basis = (
            orthonormalize(initial_basis)
            if initial_basis is not None
            else _weighted_principal_basis(self.points, mean, weights, self.intrinsic_dim)
        )
        origin = mean + basis @ (basis.T @ (query - mean))
        for iteration in range(1, self.config.max_iterations + 1):
            weights, bandwidth = self._weights(origin)
            residuals = self.points - origin[None]
            local = residuals @ basis / bandwidth
            design = np.column_stack([np.ones(len(local)), local])
            coefficients = _weighted_least_squares(design, residuals, weights, self.config.ridge)
            shifted_origin = origin + coefficients[0]
            slopes = coefficients[1:].T
            updated_basis = (
                orthonormalize(slopes)
                if np.linalg.matrix_rank(slopes) == self.intrinsic_dim
                else _weighted_principal_basis(self.points, shifted_origin, weights, self.intrinsic_dim)
            )
            updated_origin = shifted_origin + updated_basis @ (updated_basis.T @ (query - shifted_origin))
            change = np.linalg.norm(updated_origin - origin) / (1.0 + bandwidth)
            relaxation = self.config.coordinate_relaxation
            origin, basis = (
                updated_origin
                if relaxation == 1.0 or change <= self.config.tolerance
                else (1.0 - relaxation) * origin + relaxation * updated_origin,
                updated_basis,
            )
            if change <= self.config.tolerance:
                return (origin, basis, iteration, True, weights)
        return (origin, basis, self.config.max_iterations, False, weights)

    def project(self, query: np.ndarray, initial_basis: np.ndarray | None = None) -> MMLSProjection:
        query = np.asarray(query, dtype=np.float64)
        if query.shape != (self.ambient_dim,):
            raise ValueError("query must have shape [d]")
        origin, basis, iterations, converged, _ = self._local_coordinates(query, initial_basis)
        _, bandwidth = self._weights(origin)
        residuals = self.points - origin[None]
        local_unscaled = residuals @ basis
        local = local_unscaled / bandwidth
        scaled_radii = np.linalg.norm(local_unscaled, axis=1) / bandwidth
        log_weights = -0.5 * scaled_radii * scaled_radii
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        coefficients = _weighted_least_squares(
            _polynomial_design(local, self.exponents), residuals, weights, self.config.ridge
        )
        projected = origin + coefficients[0]
        derivatives = np.empty((self.ambient_dim, self.intrinsic_dim))
        for coordinate in range(self.intrinsic_dim):
            exponent = np.zeros(self.intrinsic_dim, dtype=int)
            exponent[coordinate] = 1
            index = np.flatnonzero(np.all(self.exponents == exponent[None], axis=1))[0]
            derivatives[:, coordinate] = coefficients[index] / bandwidth
        tangent_basis = (
            orthonormalize(derivatives) if np.linalg.matrix_rank(derivatives) == self.intrinsic_dim else basis
        )
        return MMLSProjection(
            point=projected,
            tangent_basis=tangent_basis,
            iterations=iterations,
            converged=converged,
            effective_neighbors=self._effective_neighbors(weights),
        )
