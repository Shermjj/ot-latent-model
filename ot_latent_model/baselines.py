"""The four baselines: Local PCA, Pullback PCA, Jacobian-SVD, and MMLS."""

import numpy as np

from .geometry import Chart, principal_basis
from .mmls import MMLSConfig, MMLSProjector


def fit_baseline(method, observations, query, flow, geometry, dimension, settings):
    if method == "local_pca":
        return Chart(query, principal_basis(observations, dimension))
    if method == "jacobian_svd":
        return Chart(geometry["center"], geometry["right"][:, :dimension] / geometry["singular"][:dimension], flow=flow)
    if method == "pullback_pca":
        pulled = flow.inverse(observations)
        rank = settings["pullback_rank"]
        if rank == "full":
            direction = principal_basis(pulled, dimension)
        else:
            frame = geometry["right"][:, : int(rank)]
            direction = frame @ principal_basis(pulled @ frame, dimension)
        return Chart(geometry["center"], direction, flow=flow)
    if method == "mmls":
        _, singular, vt = np.linalg.svd(observations - query, full_matrices=False)
        span = vt[singular > max(singular[0] * 1e-12, 1e-14)].T
        local = (observations - query) @ span
        if span.shape[1] < dimension:
            raise ValueError("Insufficient MMLS affine rank")
        if span.shape[1] == dimension:
            return Chart(query, span)
        basis = principal_basis(local, dimension)
        config = MMLSConfig(
            degree=int(settings["mmls_degree"]),
            bandwidth_scale=float(settings["mmls_bandwidth"]),
            ridge=1e-08,
            tolerance=1e-07,
            max_iterations=int(settings["mmls_updates"]),
            coordinate_relaxation=0.5,
        )
        projector = MMLSProjector(
            np.vstack([local, np.zeros((1, span.shape[1]))]), dimension, config, anchor=np.zeros(span.shape[1])
        )
        offset = projector.project(np.zeros(span.shape[1]))
        if not offset.converged:
            raise ValueError("MMLS anchor projection unresolved")
        return Chart(query, basis, projector=projector, span=span, offset=offset.point)
    raise ValueError("Unknown baseline: " + method)
