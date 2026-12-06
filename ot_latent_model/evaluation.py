import copy
from dataclasses import replace

import numpy as np
import torch
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import log_ndtr, logsumexp, roots_jacobi

from .flows import Flow
from .io import rng


def tangent_errors(estimate, truth):
    estimate, truth = np.asarray(estimate, float), np.asarray(truth, float)
    if estimate.ndim != 2 or truth.shape != estimate.shape or not 1 <= estimate.shape[1] <= estimate.shape[0]:
        raise ValueError("Tangents must have matching (D,m) shapes with 1 <= m <= D")
    bases = []
    for tangent in [estimate, truth]:
        if not np.isfinite(tangent).all():
            raise ValueError("Nonfinite tangent")
        basis, singular, _ = np.linalg.svd(tangent, full_matrices=False)
        if singular[-1] <= max(1e-12 * singular[0], 1e-14):
            raise ValueError("Tangent rank is unresolved")
        bases.append(basis)
    a, b = bases
    cosine = np.linalg.svd(a.T @ b, compute_uv=False).min()
    angle = float(np.arccos(np.clip(cosine, 0, 1)))
    return (np.degrees(angle), np.sin(angle))


def first_exit(points, derivative, query, radius, *, limit=None):
    speed = float(np.linalg.norm(derivative(np.zeros(1))))
    if not np.isfinite(speed) or speed < 1e-12:
        raise ValueError("Unresolved curve tangent")
    result = []
    for direction in [-1, 1]:
        end = radius / speed
        maximum = np.inf if limit is None else abs(limit[0 if direction < 0 else 1])
        for _ in range(18):
            end = min(end, maximum)
            grid = direction * np.linspace(0, end, 33)
            residual = np.linalg.norm(points(grid) - query, axis=1) - radius
            hits = np.flatnonzero(residual >= -radius * 1e-10)
            if len(hits):
                j = int(hits[0])
                if j == 0:
                    raise ValueError("Curve reference outside scoring ball")
                a, b = sorted([grid[j - 1], grid[j]])
                function = lambda t: float(np.linalg.norm(points(np.array([t]))[0] - query) - radius)
                if abs(function(grid[j])) < radius * 1e-09:
                    boundary = grid[j]
                else:
                    boundary = brentq(function, a, b, xtol=1e-11)
                result.append(float(boundary))
                break
            if end >= maximum:
                raise ValueError("Curve does not exit within its declared component")
            end *= 2
        else:
            raise ValueError("Unresolved first curve exit")
    return result


def quadrature_mesh(points):
    delta = np.diff(points, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if not np.isfinite(length).all() or length.sum() <= 0:
        raise ValueError("Invalid curve mesh")
    nodes, weights = np.polynomial.legendre.leggauss(3)
    values = points[:-1, None, :] + ((nodes + 1) / 2)[None, :, None] * delta[:, None, :]
    mass = (length[:, None] * weights[None] / 2).ravel()
    mass /= mass.sum()
    return (values.reshape(-1, points.shape[1]), mass)


def segment_distances(points, mesh):
    start = mesh[:-1]
    delta = np.diff(mesh, axis=0)
    norm = (delta * delta).sum(1)
    keep = norm > 1e-28
    start = start[keep]
    delta = delta[keep]
    norm = norm[keep]
    if not len(start):
        raise ValueError("Zero-length polyline")
    base = (start * delta).sum(1)
    squared_start = (start * start).sum(1)
    distances = []
    for begin in range(0, len(points), 128):
        x = points[begin : begin + 128]
        projection = x @ delta.T - base
        t = np.clip(projection / norm, 0, 1)
        squared = (x * x).sum(1)[:, None] + squared_start - 2 * x @ start.T - 2 * t * projection + t * t * norm
        distances.extend(np.sqrt(np.maximum(squared.min(1), 0)))
    return np.asarray(distances)


def curve_metric(chart, truth, query, radius, settings, *, truth_interval=None):
    if radius <= 0:
        raise ValueError("Positive scoring radius required")
    estimated = lambda t: chart.points(np.asarray(t)[:, None])
    derivative = lambda t: chart.jacobians(np.asarray(t)[:, None])[:, :, 0]
    domain = first_exit(estimated, derivative, query, radius)
    target = first_exit(truth.points, truth.derivatives, query, radius, limit=truth_interval)
    previous = None
    diagnostics = []
    for resolution in settings["curve_resolutions"]:
        fitted = estimated(np.linspace(*domain, resolution + 1))
        clean = truth.points(np.linspace(*target, resolution + 1))
        # Allow small boundary roundoff from float32 map evaluation.
        boundary_tolerance = 1e-4 * radius
        for mesh in [fitted, clean]:
            distances = np.linalg.norm(mesh - query, axis=1)
            if not np.isfinite(distances).all():
                raise ValueError("Curve scoring mesh is nonfinite")
            if np.any(distances > radius + boundary_tolerance) or np.any(
                abs(distances[[0, -1]] - radius) > boundary_tolerance
            ):
                raise ValueError("Curve scoring domain unresolved: outside ball or unstable endpoints")
        a, wa = quadrature_mesh(clean)
        b, wb = quadrature_mesh(fitted)
        forward = np.sqrt(np.sum(wa * segment_distances(a, fitted) ** 2)) / radius
        reverse = np.sqrt(np.sum(wb * segment_distances(b, clean) ** 2)) / radius
        score = float(np.sqrt((forward**2 + reverse**2) / 2))
        current = np.array([forward, reverse, score])
        diagnostics.append(dict(resolution=resolution, forward=float(forward), reverse=float(reverse), value=score))
        if previous is not None and np.all(
            abs(current - previous) <= settings["absolute_tolerance"] + settings["relative_tolerance"] * current
        ):
            return (score, dict(refinement=diagnostics, domain=domain))
        previous = current
    raise ValueError("Curve quadrature unresolved: " + str(diagnostics[-2:]))


def _project_scipy(
    chart,
    targets,
    *,
    query=None,
    radius=None,
    starts=3,
    seed=0,
    iterations=200,
    initial_coordinates=None,
    return_coordinates=False,
):
    from functools import lru_cache

    m = chart.dimension
    if initial_coordinates is None:
        origin = chart.points(np.zeros((1, m)))[0]
        jac = chart.jacobians(np.zeros((1, m)))[0]
        guesses = (targets - origin) @ np.linalg.pinv(jac).T
        eigenvalues, vectors = np.linalg.eigh(jac.T @ jac)
        if eigenvalues.min() <= 1e-14 * eigenvalues.max():
            raise ValueError("Projection chart tangent rank is unresolved")
        transform = (vectors / np.sqrt(eigenvalues)) @ vectors.T
        scale = max(float(np.linalg.norm(targets - origin, axis=1).max()), 0.001) / np.sqrt(m)
    predictions, converged, coordinates = [], [], []
    for index, target in enumerate(targets):
        best = None

        def keep_candidate(point, u, success=False):
            nonlocal best
            feasible = radius is None or np.linalg.norm(point - query) <= radius * (1 + 1e-6)
            if np.isfinite(point).all() and feasible:
                candidate = (float(np.sum((point - target) ** 2)), point, success, np.asarray(u).copy())
                tolerance = 1e-11 * (1 + candidate[0])
                better = best is None or candidate[0] < best[0] - tolerance
                converged_tie = (
                    success and best is not None and not best[2] and abs(candidate[0] - best[0]) <= tolerance
                )
                if better or converged_tie:
                    best = candidate

        @lru_cache(maxsize=1)
        def point_at(u):
            point = chart.points(np.asarray(u)[None])[0]
            keep_candidate(point, u)
            return point

        @lru_cache(maxsize=1)
        def tangent_at(u):
            return chart.jacobians(np.asarray(u)[None])[0]

        if initial_coordinates is None:
            initials = [guesses[index], np.zeros(m)]
            initials.extend(rng(seed, index, "projection").normal(size=(max(0, starts - 2), m)) @ transform.T * scale)
        else:
            initials = initial_coordinates[index]
        for initial in initials:
            try:
                initial = initial.copy()
                if radius is not None:
                    for _ in range(40):
                        if np.linalg.norm(point_at(tuple(initial)) - query) <= radius * (1 + 1e-6):
                            break
                        initial *= 0.5
                point_at(tuple(initial))
                if radius is None:
                    fit = least_squares(
                        lambda u: point_at(tuple(u)) - target,
                        initial,
                        jac=lambda u: tangent_at(tuple(u)),
                        max_nfev=iterations,
                        ftol=1e-9,
                        xtol=1e-9,
                        gtol=1e-8,
                    )
                else:
                    objective = lambda u: 0.5 * np.sum((point_at(tuple(u)) - target) ** 2)
                    gradient = lambda u: tangent_at(tuple(u)).T @ (point_at(tuple(u)) - target)
                    constraint = lambda u: radius**2 - np.sum((point_at(tuple(u)) - query) ** 2)
                    constraint_jac = lambda u: -2 * tangent_at(tuple(u)).T @ (point_at(tuple(u)) - query)
                    fit = minimize(
                        objective,
                        initial,
                        jac=gradient,
                        method="SLSQP",
                        constraints=[dict(type="ineq", fun=constraint, jac=constraint_jac)],
                        options=dict(maxiter=iterations, ftol=1e-11),
                    )
                point = point_at(tuple(fit.x))
                keep_candidate(point, fit.x, bool(fit.success))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                continue
        if best is None:
            raise ValueError("No finite feasible chart projection")
        _, point, success, coordinate = best
        predictions.append(point)
        converged.append(success)
        coordinates.append(coordinate)
    result = (np.asarray(predictions), np.asarray(converged))
    return (*result, np.asarray(coordinates)) if return_coordinates else result


def _flow_points_and_jacobians(chart, coordinates):
    flow = chart.flow
    u = np.asarray(coordinates, dtype=float).reshape(-1, chart.dimension)
    latent = chart.center + u @ chart.loading.T
    directions = np.broadcast_to(chart.loading, (len(u), *chart.loading.shape))
    with torch.no_grad():
        points, jacobians = flow.push(flow.tensor(latent), flow.tensor(directions))
        return ((points + flow.tensor(flow.mean)).cpu().numpy(), jacobians.cpu().numpy())


def project(
    chart,
    targets,
    *,
    query=None,
    radius=None,
    starts=3,
    seed=0,
    iterations=200,
    initial_coordinates=None,
    return_coordinates=False,
):
    targets = np.asarray(targets, dtype=float)
    m = chart.dimension
    if initial_coordinates is not None:
        initial_coordinates = np.asarray(initial_coordinates, dtype=float)
        if initial_coordinates.shape != (len(targets), m) or not np.isfinite(initial_coordinates).all():
            raise ValueError("Initial projection coordinates must be finite (N,m)")
    if not len(targets):
        result = (np.empty_like(targets), np.empty(0, dtype=bool))
        return (*result, np.empty((0, m))) if return_coordinates else result
    if chart.projector is not None:
        return _project_scipy(
            chart,
            targets,
            query=query,
            radius=radius,
            starts=starts,
            seed=seed,
            iterations=iterations,
            initial_coordinates=None if initial_coordinates is None else initial_coordinates[:, None],
            return_coordinates=return_coordinates,
        )
    if (
        chart.flow is not None
        and getattr(chart.flow, "pixel_factors", None) is not None
        and chart.flow.dtype == torch.float32
    ):
        chart = replace(chart, flow=chart.flow.refined(factor=1))
    origin = chart.points(np.zeros((1, m)))[0]
    tangent = chart.jacobians(np.zeros((1, m)))[0]
    if chart.flow is None:
        coordinates = (targets - origin) @ np.linalg.pinv(chart.loading).T
        predictions = chart.points(coordinates)
        if radius is not None and np.linalg.norm(origin - query) < 1e-10:
            delta = predictions - query
            scale = np.minimum(1.0, radius / np.maximum(np.linalg.norm(delta, axis=1), 1e-30))
            predictions = query + scale[:, None] * delta
            coordinates *= scale[:, None]
        elif radius is not None:
            return _project_scipy(
                chart,
                targets,
                query=query,
                radius=radius,
                starts=starts,
                seed=seed,
                iterations=iterations,
                initial_coordinates=None if initial_coordinates is None else initial_coordinates[:, None],
                return_coordinates=return_coordinates,
            )
        result = (predictions, np.ones(len(targets), dtype=bool))
        return (*result, coordinates) if return_coordinates else result
    eigenvalues, vectors = np.linalg.eigh(tangent.T @ tangent)
    if eigenvalues.min() <= 1e-14 * eigenvalues.max():
        raise ValueError("Projection chart tangent rank is unresolved")
    transform = vectors / np.sqrt(eigenvalues) @ vectors.T
    chart = replace(chart, loading=chart.loading @ transform)
    tangent = tangent @ transform
    scale = max(float(np.linalg.norm(targets - origin, axis=1).max()), 0.001)
    if initial_coordinates is None:
        linear = (targets - origin) @ tangent
        initial = [linear, np.zeros_like(linear)]
        random = rng(seed, "projection_starts")
        initial.extend(random.normal(size=linear.shape) * scale / np.sqrt(m) for _ in range(max(0, starts - 2)))
    else:
        initial = [np.linalg.solve(transform, initial_coordinates.T).T]
    coordinates = np.stack(initial).reshape(-1, m)
    repeated = np.tile(targets, (len(initial), 1))
    if radius is not None:
        for _ in range(40):
            outside = np.linalg.norm(chart.points(coordinates) - query, axis=1) > radius * (1 + 1e-6)
            if not outside.any():
                break
            coordinates[outside] *= 0.5
    damping = np.full(len(coordinates), 0.0001)
    stationary = np.zeros(len(coordinates), dtype=bool)
    trust = 2 * scale
    for iteration in range(iterations):
        active = np.flatnonzero(~stationary)
        if not len(active):
            break
        if getattr(chart.flow, "pixel_factors", None) is not None:
            points, jacobian = _flow_points_and_jacobians(chart, coordinates[active])
        else:
            points = chart.points(coordinates[active])
            jacobian = chart.jacobians(coordinates[active])
        residual = points - repeated[active]
        objective = np.sum(residual * residual, axis=1)
        gradient = np.einsum("ndm,nd->nm", jacobian, residual)
        stationary[active] = np.linalg.norm(gradient, axis=1) <= 1e-6 * (1 + np.sqrt(objective))
        if stationary.all():
            break
        current = coordinates[active]
        targets_active = repeated[active]
        hessian = np.einsum("ndi,ndj->nij", jacobian, jacobian)
        regularizer = damping[active] * np.maximum(np.trace(hessian, axis1=1, axis2=2) / m, 1e-12)
        step = np.linalg.solve(hessian + regularizer[:, None, None] * np.eye(m), -gradient[..., None])[..., 0]
        step *= np.minimum(1.0, trust / np.maximum(np.linalg.norm(step, axis=1), 1e-30))[:, None]
        best = objective.copy()
        updated = current.copy()
        accepted = np.zeros(len(active), bool)
        for fraction in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            pending = np.flatnonzero(~(accepted | stationary[active]))
            if not len(pending):
                break
            candidate = current[pending] + fraction * step[pending]
            values = chart.points(candidate)
            loss = np.sum((values - targets_active[pending]) ** 2, axis=1)
            valid = np.isfinite(loss) & (loss < objective[pending])
            if radius is not None:
                valid &= np.linalg.norm(values - query, axis=1) <= radius * (1 + 1e-8)
            selected = pending[valid]
            best[selected] = loss[valid]
            updated[selected] = candidate[valid]
            accepted[selected] = True
        small_step = np.linalg.norm(updated - current, axis=1) <= 1e-6 * (1 + np.linalg.norm(current, axis=1))
        small_change = abs(objective - best) <= 1e-8 * (1 + objective)
        stationary[active] |= accepted & small_step & small_change
        coordinates[active] = updated
        damping[active] = np.where(
            accepted, np.maximum(damping[active] * 0.3, 1e-10), np.minimum(damping[active] * 10, 1e12)
        )
        if np.all(stationary | (damping >= 1e10)):
            break
    points = chart.points(coordinates)
    distances = np.sum((points - repeated) ** 2, axis=1).reshape(len(initial), len(targets))
    if radius is not None:
        feasible = np.linalg.norm(points - query, axis=1).reshape(distances.shape) <= radius * (1 + 1e-6)
        distances = np.where(feasible, distances, np.inf)
    chosen = distances.argmin(axis=0)
    indices = chosen * len(targets) + np.arange(len(targets))
    prediction = points[indices]
    converged = stationary[indices]
    selected_coordinates = coordinates[indices].copy()
    if radius is not None:
        unresolved = ~np.isfinite(distances.min(axis=0)) | ~converged
        if unresolved.any():
            corrected, success, refined_coordinates = _project_scipy(
                chart,
                targets[unresolved],
                query=query,
                radius=radius,
                iterations=iterations,
                initial_coordinates=selected_coordinates[unresolved, None, :],
                return_coordinates=True,
            )
            before = distances.min(axis=0)[unresolved]
            after = np.sum((corrected - targets[unresolved]) ** 2, axis=1)
            # Prefer a converged equivalent point only within the solver's loss tolerance.
            use = (after < before) | (success & (after <= before + 1e-8 * (1 + before)))
            selected = np.flatnonzero(unresolved)[use]
            prediction[selected] = corrected[use]
            converged[selected] = success[use]
            selected_coordinates[selected] = refined_coordinates[use]
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite chart projection")
    result = (prediction, converged)
    original_coordinates = selected_coordinates @ transform.T
    return (*result, original_coordinates) if return_coordinates else result


def directions(m, level):
    if m == 1:
        return (np.array([[-1.0], [1.0]]), np.ones(2) / 2)
    if m == 2:
        angle = np.arange(2 * level) * np.pi / level
        return (np.c_[np.cos(angle), np.sin(angle)], np.ones(2 * level) / (2 * level))
    z, w = roots_jacobi(level, (m - 3) / 2, (m - 3) / 2)
    w /= w.sum()
    lower, lw = directions(m - 1, level)
    values = np.concatenate(
        [np.broadcast_to(z[:, None, None], (level, len(lower), 1)), np.sqrt(1 - z * z)[:, None, None] * lower[None]],
        axis=2,
    )
    return (values.reshape(-1, m), (w[:, None] * lw).ravel())


def nearest_cap(points, frame, m, radius):
    a = points @ frame[:, 0]
    b = points @ frame[:, 1 : m + 1]
    norm = np.linalg.norm(b, axis=1)
    omega = np.divide(b, norm[:, None], out=np.zeros_like(b), where=norm[:, None] > 1e-14)
    omega[norm <= 1e-14, 0] = 1
    theta = np.clip(np.arctan2(norm, a), 0, 2 * np.arcsin(radius / 2))
    return np.cos(theta)[:, None] * frame[:, 0] + np.sin(theta)[:, None] * (omega @ frame[:, 1 : m + 1].T)


def sphere_integral(chart, frame, radius, level, settings):
    m = chart.dimension
    q = frame[:, 0]
    jac = chart.jacobians(np.zeros((1, m)))[0]
    vals, vecs = np.linalg.eigh(jac.T @ jac)
    if vals.min() < 1e-12 * vals.max():
        raise ValueError("Surface chart has unresolved rank")
    transform = vecs / np.sqrt(vals) @ vecs.T
    chart = replace(chart, loading=chart.loading @ transform)
    omega, aw = directions(m, level)
    t, rw = roots_jacobi(level, 0, m - 1)
    t = (t + 1) / 2
    rw /= rw.sum()
    if len(omega) * level > settings["surface_max_nodes"]:
        raise ValueError("Surface quadrature node budget exhausted")
    hi = np.full(len(omega), radius)
    for _ in range(12):
        inside = np.linalg.norm(chart.points(omega * hi[:, None]) - q, axis=1) < radius
        if not inside.any():
            break
        hi[inside] *= 2
    else:
        raise ValueError("Surface radial exits unresolved")
    lo = np.zeros_like(hi)
    for _ in range(32):
        mid = (lo + hi) / 2
        inside = np.linalg.norm(chart.points(omega * mid[:, None]) - q, axis=1) <= radius
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    boundary = (lo + hi) / 2
    for factor in [0.25, 0.5, 0.75, 1.2, 1.5, 2.0]:
        distance = np.linalg.norm(chart.points(omega * (factor * boundary)[:, None]) - q, axis=1)
        if (
            factor < 1
            and np.any(distance > radius * (1 + 1e-06))
            or (factor > 1 and np.any(distance < radius * (1 - 1e-06)))
        ):
            raise ValueError("Surface scoring component is not resolved as star-shaped")
    coordinates = (omega[:, None] * boundary[:, None, None] * t[None, :, None]).reshape(-1, m)
    points = chart.points(coordinates)
    singular = np.linalg.svd(chart.jacobians(coordinates), compute_uv=False)
    if np.any(singular[:, -1] < 1e-10 * singular[:, 0]):
        raise ValueError("Surface rank loss")
    weight = (aw[:, None] * rw[None] * boundary[:, None] ** m).ravel() * singular.prod(1)
    volume = float(weight.sum())
    reverse = float(np.sum(weight * np.sum((points - nearest_cap(points, frame, m, radius)) ** 2, axis=1)) / volume)
    theta = 2 * np.arcsin(radius / 2) * t
    truth = np.cos(theta)[None, :, None] * q + np.sin(theta)[None, :, None] * (omega @ frame[:, 1 : m + 1].T)[:, None]
    truth_weight = aw[:, None] * rw[None] * np.sinc(theta[None] / np.pi) ** (m - 1)
    truth_weight /= truth_weight.sum()
    prediction, converged = project(
        chart,
        truth.reshape(-1, len(q)),
        query=q,
        radius=radius,
        starts=settings["projection_starts"],
        iterations=settings["projection_updates"],
    )
    forward = float(np.sum(truth_weight.ravel() * np.sum((prediction - truth.reshape(-1, len(q))) ** 2, axis=1)))
    if not converged.all():
        raise ValueError("Surface projection stopping criterion unresolved")
    return np.array(
        [np.sqrt(forward) / radius, np.sqrt(reverse) / radius, np.sqrt((forward + reverse) / 2) / radius, volume]
    )


def sphere_metric(chart, frame, radius, settings):
    previous = None
    for level in settings["surface_levels"]:
        current = sphere_integral(chart, frame, radius, level, settings)
        if previous is not None:
            score_ok = np.all(
                abs(current[:3] - previous[:3])
                <= settings["absolute_tolerance"] + settings["relative_tolerance"] * current[:3]
            )
            volume_ok = abs(current[3] / previous[3] - 1) <= settings["relative_tolerance"]
            if score_ok and volume_ok:
                return (float(current[2]), dict(level=level, numerical_policy="polar_surface_volume"))
        previous = current
    raise ValueError("Surface-volume quadrature unresolved")


def _log_integrand(chart, observations, coordinates, sigma, tau, smoothing):
    points = chart.points(coordinates[:, None])
    tangent = chart.jacobians(coordinates[:, None])[:, :, 0]
    speed = np.linalg.norm(tangent, axis=1)
    if np.any(speed <= 0) or not np.isfinite(speed).all():
        raise ValueError("Unresolved likelihood tangent")
    unit = tangent / speed[:, None]
    residual = observations[:, None] - points[None]
    parallel = np.einsum("nqd,qd->nq", residual, unit)
    perpendicular = residual - parallel[:, :, None] * unit[None]
    normal, tangential = sigma**2 + smoothing**2, tau**2 + smoothing**2
    quadratic = np.sum(perpendicular**2, axis=-1) / normal + parallel**2 / tangential
    d = observations.shape[1]
    log_constant = -0.5 * (d * np.log(2 * np.pi) + (d - 1) * np.log(normal) + np.log(tangential))
    values = log_constant - 0.5 * quadratic - 0.5 * coordinates**2 - 0.5 * np.log(2 * np.pi)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite likelihood integrand")
    return values, log_constant


def _adaptive_density(
    chart, observations, sigma, tau, smoothing, partitions, *, tolerance=1e-6, max_nodes=262144, extent=12.0
):
    if partitions < 1 or extent <= 0 or tolerance <= 0 or max_nodes < 48 * partitions:
        raise ValueError("Invalid adaptive likelihood budget")
    bounds = np.linspace(-extent, extent, partitions + 1)
    intervals = np.c_[bounds[:-1], bounds[1:]]
    nodes = 0
    history = []

    def integrate(intervals):
        nonlocal nodes
        results = []
        for order in [16, 32]:
            x, w = np.polynomial.legendre.leggauss(order)
            half = np.diff(intervals, axis=1)[:, 0] / 2
            coordinates = (intervals.mean(1)[:, None] + half[:, None] * x).ravel()
            values, constant = _log_integrand(chart, observations, coordinates, sigma, tau, smoothing)
            values = values.reshape(len(observations), len(intervals), order)
            results.append(logsumexp(values + np.log(w)[None, None], axis=-1).T + np.log(half)[:, None])
            nodes += len(coordinates)
        return *results, constant

    low, high, constant = integrate(intervals)
    previous = None
    confirmation = False
    while nodes <= max_nodes:
        logs = logsumexp(high, axis=0)
        error = np.abs(np.expm1(np.clip(low - high, -700, 700))) * np.exp(high - logs[None])
        relative_error = error.sum(0)
        tail = float(np.exp(constant + np.log(2) + log_ndtr(-extent) - logs.min()))
        change = float(np.max(abs(logs - previous))) if previous is not None else None
        history.append(
            dict(
                nodes=nodes,
                intervals=len(intervals),
                nll=float(-logs.mean()),
                max_estimated_relative_error=float(relative_error.max()),
                max_log_change=change,
                max_relative_tail_bound=tail,
            )
        )
        qualified = relative_error.max() < tolerance and tail < tolerance
        if qualified and confirmation and change is not None and change < tolerance:
            return logs, history
        if qualified:
            selected = np.arange(len(intervals))
            confirmation = True
        else:
            # Refine the intervals contributing the most error across observations.
            importance = error.max(1)
            selected = np.argsort(importance)[-min(32, np.count_nonzero(importance)) :]
            confirmation = False
        if not len(selected):
            raise ValueError("No refinable likelihood intervals")
        previous = logs
        split = intervals[selected]
        mid = split.mean(1)
        children = np.concatenate([np.c_[split[:, 0], mid], np.c_[mid, split[:, 1]]])
        new_low, new_high, _ = integrate(children)
        keep = np.ones(len(intervals), bool)
        keep[selected] = False
        intervals = np.concatenate([intervals[keep], children])
        low = np.concatenate([low[keep], new_low])
        high = np.concatenate([high[keep], new_high])
    raise ValueError("Adaptive likelihood node budget exhausted: " + str(history[-1]))


def likelihood(chart, observations, sigma, tau, settings):
    if chart.dimension != 1:
        raise ValueError("Likelihood diagnostic requires scalar latent coordinates")
    smoothing = float(settings["smoothing"])
    if smoothing <= 0 or sigma < 0 or tau < 0:
        raise ValueError("Positive smoothing and nonnegative noise scales required")
    partitions = settings["likelihood_partitions"]
    if len(partitions) != 2 or partitions[0] == partitions[1]:
        raise ValueError("Two distinct likelihood partitions are required")
    tolerance = float(settings["likelihood_tolerance"])
    estimates, records = [], []
    for count in partitions:
        logs, history = _adaptive_density(
            chart,
            observations,
            sigma,
            tau,
            smoothing,
            count,
            tolerance=tolerance,
            max_nodes=settings["likelihood_max_nodes"],
            extent=settings["likelihood_extent"],
        )
        estimates.append(logs)
        records.append(dict(initial_intervals=count, **history[-1]))
    change = float(np.max(abs(estimates[0] - estimates[1])))
    if change > tolerance:
        raise ValueError("Independent likelihood partitions disagree")
    return float(-estimates[-1].mean()), dict(
        rule="positive_adaptive",
        smoothing=smoothing,
        extent=settings["likelihood_extent"],
        partitions=records,
        max_log_change=change,
    )


def evaluate(chart, evaluation, query, case, settings, *, failure_reason=None):
    rows = []
    arrays = {}
    kind = evaluation["kind"]
    numerics = settings["evaluation"]
    if (
        kind in {"curve", "sphere"}
        and isinstance(getattr(chart, "flow", None), Flow)
        and chart.flow.device.type == "cuda"
        and len(query) <= 8
        and chart.dimension <= 3
    ):
        # Tiny ODE batches are faster on CPU; keep large sphere quadratures on GPU.
        flow = chart.flow
        chart = replace(
            chart,
            flow=Flow(
                copy.deepcopy(flow.model),
                flow.config,
                flow.mean,
                device="cpu",
                dtype="float64",
                steps=flow.steps,
                batch_size=flow.batch_size,
            ),
        )

    def measure(name, view, function):
        try:
            if chart is None:
                raise ValueError(failure_reason or "Fit unavailable")
            value, diagnostics = function()
            if not np.isfinite(value):
                raise ValueError("Nonfinite metric")
            diagnostics["evaluation_device"] = str(getattr(getattr(chart, "flow", None), "device", "cpu"))
            rows.append(
                dict(metric=name, view=view, value=float(value), available=True, reason="", diagnostics=diagnostics)
            )
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
            rows.append(dict(metric=name, view=view, value=None, available=False, reason=str(error), diagnostics={}))

    def qualified_metric(operation):
        value, diagnostics = operation(chart)
        if chart.flow is not None and numerics["refine_flow"]:
            fine_value, _ = operation(replace(chart, flow=chart.flow.refined()))
            difference = abs(value - fine_value)
            diagnostics["integration_change"] = difference
            if difference > numerics["absolute_tolerance"] + numerics["relative_tolerance"] * abs(fine_value):
                raise ValueError("Metric flow integration refinement unresolved")
        return (value, diagnostics)

    def tangent_metric(current, truth, component):
        coordinates = np.zeros((1, current.dimension))
        value = tangent_errors(current.jacobians(coordinates)[0], truth)[component]
        diagnostics = {}
        if current.projector is not None:
            fine = tangent_errors(current.jacobians(coordinates, step=5e-6)[0], truth)[component]
            change = abs(value - fine)
            diagnostics["finite_difference_change"] = change
            if change > numerics["absolute_tolerance"] + numerics["relative_tolerance"] * abs(fine):
                raise ValueError("Tangent finite-difference refinement unresolved")
        return value, diagnostics

    if kind == "curve":
        for view, value in numerics["views"].items():
            radius = evaluation.get("scoring_radius")
            if radius is None:
                radius = 0.8 * case["radius"] if value == "0.8r" else float(value)
            measure(
                "normalized_set_rms",
                view,
                lambda: qualified_metric(
                    lambda current: curve_metric(
                        current, evaluation["truth"], query, radius, numerics, truth_interval=evaluation.get("interval")
                    )
                ),
            )
        measure(
            "tangent_angle",
            "query",
            lambda: qualified_metric(
                lambda current: tangent_metric(current, evaluation["truth"].derivatives([0])[0][:, None], 0)
            ),
        )
    elif kind == "sphere":
        radius = numerics["radius"]
        measure(
            "normalized_set_rms",
            "fixed",
            lambda: qualified_metric(lambda current: sphere_metric(current, evaluation["frame"], radius, numerics)),
        )
        measure(
            "tangent_projector",
            "query",
            lambda: qualified_metric(
                lambda current: tangent_metric(current, evaluation["frame"][:, 1 : current.dimension + 1], 1)
            ),
        )
    elif kind == "image":

        def reconstruction():
            targets = evaluation["targets"]
            radius = evaluation.get("domain_radius")
            starts = numerics["projection_starts"]
            if chart.projector is not None and numerics.get("mmls_projection_starts") is not None:
                starts = numerics["mmls_projection_starts"]
            prediction, converged, coordinates = project(
                chart,
                targets,
                query=query,
                radius=radius,
                starts=starts,
                iterations=numerics["projection_updates"],
                return_coordinates=True,
            )
            errors = np.mean((prediction - targets) ** 2, axis=1) / evaluation["pixel_scale"] ** 2
            arrays.update(
                predictions=prediction,
                projection_coordinates=coordinates,
                projection_converged=converged,
                target_mse=errors,
                target_ids=evaluation["target_ids"],
                support_ids=evaluation["support_ids"],
            )
            diagnostics = dict(converged_fraction=float(converged.mean()))
            if chart.flow is not None and numerics["refine_flow"]:
                fine = replace(chart, flow=chart.flow.refined())
                refined, fine_converged = project(
                    fine,
                    targets,
                    query=query,
                    radius=radius,
                    iterations=numerics["projection_updates"],
                    initial_coordinates=coordinates,
                )
                diagnostics["refined_converged_fraction"] = float(fine_converged.mean())
                diagnostics["refinement_initialization"] = "saved projection coordinates"
                fine_mse = float(np.mean((refined - targets) ** 2) / evaluation["pixel_scale"] ** 2)
                change = abs(fine_mse - float(errors.mean()))
                diagnostics["integration_change"] = change
                if change > 1e-08 + numerics["relative_tolerance"] * fine_mse:
                    raise ValueError("Reconstruction integration refinement unresolved")
            return (float(errors.mean()), diagnostics)

        measure("mse", "targets", reconstruction)
    return (rows, arrays)
