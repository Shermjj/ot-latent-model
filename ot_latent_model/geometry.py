from dataclasses import dataclass

import numpy as np

from .io import save_arrays


def orthonormalize(matrix):
    q, r = np.linalg.qr(np.atleast_2d(matrix), mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return q * signs


def principal_basis(points, dimension):
    points = np.asarray(points)
    if points.ndim != 2 or not 1 <= dimension <= points.shape[1] or len(points) <= dimension:
        raise ValueError("PCA requires (N,D) with N>m and D>m")
    return np.linalg.svd(points - points.mean(0), full_matrices=False)[2][:dimension].T


@dataclass
class Chart:
    center: np.ndarray
    loading: np.ndarray
    flow: object = None
    projector: object = None
    span: np.ndarray = None
    offset: np.ndarray = None

    @property
    def dimension(self):
        return self.loading.shape[1]

    @property
    def anchor(self):
        return self.points(np.zeros((1, self.dimension)))[0]

    def points(self, coordinates):
        u = np.asarray(coordinates, dtype=float).reshape(-1, self.dimension)
        if self.projector is not None:
            values = []
            for point in u @ self.loading.T:
                result = self.projector.project(point)
                if not result.converged:
                    raise ValueError("MMLS coordinate projection did not converge")
                values.append(result.point)
            return self.center + (np.asarray(values) - self.offset) @ self.span.T
        points = self.center + u @ self.loading.T
        return points if self.flow is None else self.flow.forward(points)

    def jacobians(self, coordinates, *, step=1e-05):
        u = np.asarray(coordinates, dtype=float).reshape(-1, self.dimension)
        if self.projector is not None:
            h = float(step)
            if not np.isfinite(h) or h <= 0:
                raise ValueError("Finite-difference step must be positive")
            return np.stack(
                [(self.points(u + h * e) - self.points(u - h * e)) / (2 * h) for e in np.eye(self.dimension)], axis=-1
            )
        loading = np.broadcast_to(self.loading, (len(u), *self.loading.shape))
        if self.flow is None:
            return loading.copy()
        return self.flow.jvp(self.center + u @ self.loading.T, loading)

    def save(self, path):
        values = dict(center=self.center, loading=self.loading)
        if self.projector is not None:
            values.update(span=self.span, offset=self.offset, support=self.projector.points)
        save_arrays(path, **values)
