import json
import time
from pathlib import Path

import numpy as np
import torch

from .geometry import Chart, principal_basis
from .io import digest, rng, save_arrays, seed


def fixed_ridge(features, perturbations, observed, strength, feature_floor=1e-08):
    x, z = (np.asarray(features, dtype=np.float64), np.asarray(perturbations, dtype=np.float64))
    if x.ndim != 2 or z.ndim != 2 or len(x) != len(z) or (len(x) < 2):
        raise ValueError("Ridge requires paired matrices of training features and perturbations")
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Nonfinite ridge training bank")
    mean, scale = (x.mean(0), np.maximum(x.std(0), feature_floor))
    f = (x - mean) / scale
    intercept = z.mean(0)
    centered = z - intercept
    b, r = f.shape
    if r <= b:
        system = f.T @ f + b * strength * np.eye(r)
        weights = np.linalg.solve(system, f.T @ centered)
    else:
        system = f @ f.T + b * strength * np.eye(b)
        weights = f.T @ np.linalg.solve(system, centered)
    observed_z = (np.asarray(observed) - mean) / scale
    prediction = observed_z @ weights + intercept
    if not np.isfinite(prediction).all() or not np.isfinite(weights).all():
        raise ValueError("Nonfinite ridge solution or observed score prediction")
    error = f @ weights + intercept - z
    diagnostics = dict(
        feature_count=r,
        ridge_strength=float(strength),
        training_mse=float(np.mean(error**2)),
        ridge_objective=float(np.sum(error**2) / b + strength * np.sum(weights**2)),
        observed_max_standardized_feature=float(np.max(np.abs(observed_z))),
        observed_feature_rms_z=float(np.sqrt(np.mean(observed_z**2))),
    )
    return (
        prediction,
        diagnostics,
        dict(feature_mean=mean, feature_scale=scale, ridge_intercept=intercept, ridge_weights=weights),
    )


def summary(values, query, settings, basis):
    residual = values - query
    kind = settings["summary"]
    if kind == "diagonal":
        return torch.cat([residual.mean(1), residual.square().mean(1)], 1).double().cpu().numpy()
    projected = residual if kind == "full" else residual @ basis
    second = torch.einsum("bni,bnj->bij", projected, projected) / values.shape[1]
    upper = torch.triu_indices(projected.shape[-1], projected.shape[-1], device=values.device)
    features = [projected.mean(1).double(), second[:, upper[0], upper[1]].double()]
    if kind == "projected":
        orthogonal = residual.double() - projected.double() @ basis.double().T
        features.append(orthogonal.square().sum(-1).mean(1, keepdim=True))
    if kind not in {"full", "projected"}:
        raise ValueError("Unknown summary: " + kind)
    return torch.cat(features, 1).cpu().numpy()


def noise_scales(observations, dimension, settings):
    singular = np.linalg.svd(observations - observations.mean(0), compute_uv=False)
    variance = singular**2 / (len(observations) - 1)
    residual = float(variance[dimension:].sum() / (observations.shape[1] - dimension))
    base = settings["known_noise_sd"]
    if base is None:
        base = np.sqrt(max(residual, 0))
    sigma = float(base) * settings["normal_multiplier"]
    tau = float(base) * settings["tangent_multiplier"]
    if not np.isfinite([sigma, tau]).all() or min(sigma, tau) < 0:
        raise ValueError("Invalid working noise")
    return (sigma, tau, float(variance[:dimension].sum()))


def loading_start(observations, query, flow, geometry, dimension, settings):
    frame = geometry["right"]
    k = frame.shape[1]
    if settings["initialization"] == "pullback":
        pulled = (flow.inverse(observations) - geometry["center"]) @ frame
        q = np.linalg.svd(pulled - pulled.mean(0), full_matrices=False)[2][:dimension].T
    elif settings["initialization"] == "local_pca":
        tangent = principal_basis(observations, dimension)
        pulled = (geometry["left"].T @ tangent) / geometry["singular"][:, None]
        if np.linalg.matrix_rank(pulled) < dimension:
            raise ValueError("PCA initializer is unresolved in the retained loading frame")
        q = np.linalg.qr(pulled, mode="reduced")[0]
    else:
        q = np.linalg.qr(rng(settings["seed"], "initialization").normal(size=(k, dimension)), mode="reduced")[0]
    sigma, tau, spread = noise_scales(observations, dimension, settings)
    speed = np.linalg.norm(geometry["left"] * geometry["singular"] @ q)
    if speed <= 1e-12 or spread <= 0:
        raise ValueError("Degenerate loading initialization")
    alpha = settings["initial_spread_multiplier"] * np.sqrt(spread) / speed
    if settings["initial_cap"] is not None:
        alpha = min(alpha, settings["initial_cap"])
    initial = alpha * q
    scale = alpha / np.sqrt(k)
    return (initial, scale, sigma, tau)


def projected_noise(tangent, normal_draw, tangent_draw, sigma, tau):
    if tangent.shape[-1] == 1 and not tau:
        direction = tangent[..., 0]
        length = torch.linalg.vector_norm(direction, dim=1, keepdim=True)
        if not torch.isfinite(length).all() or (length < 1e-12).any():
            raise ValueError("Unresolved simulated tangent rank")
        direction = direction / length
        return sigma * (normal_draw - direction * (direction * normal_draw).sum(1, keepdim=True))
    basis, triangular = torch.linalg.qr(tangent, mode="reduced")
    if not torch.isfinite(triangular).all() or (torch.diagonal(triangular, dim1=-2, dim2=-1).abs() < 1e-12).any():
        raise ValueError("Unresolved simulated tangent rank")
    normal = normal_draw - torch.einsum("ndm,nm->nd", basis, torch.einsum("ndm,nd->nm", basis, normal_draw))
    noise = sigma * normal
    if tau:
        noise = noise + tau * torch.einsum("ndm,nm->nd", basis, tangent_draw)
    return noise


def fit_fsm(observations, query, flow, geometry, dimension, settings, *, checkpoint=None):
    observations = np.asarray(observations, float)
    query = np.asarray(query, float)
    b = int(settings["datasets"])
    updates = int(settings["updates"])
    if b < 4 or b % 2 or updates < 1 or (len(observations) <= dimension):
        raise ValueError("Positive updates, even B>=4, and N>m required")
    if settings["width"] <= 0 or settings["ridge"] <= 0:
        raise ValueError("Positive width and ridge required")
    width = float(settings["width"])
    root = int(settings["seed"])
    frame = geometry["right"]
    if not 1 <= dimension < flow.dimension or frame.shape[1] < dimension:
        raise ValueError("FSM requires 1 <= m < D and a loading frame with at least m columns")
    center = geometry["center"]
    initial, scale, sigma, tau = loading_start(observations, query, flow, geometry, dimension, settings)
    theta = initial / scale
    moment = np.zeros_like(theta)
    variance = np.zeros_like(theta)
    trace = []
    trajectory = {0: frame @ initial}
    identity = digest([settings, observations, query, geometry])
    checkpoint = Path(checkpoint) if checkpoint is not None else None
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint) as saved:
            if str(saved["identity"]) != identity:
                raise ValueError("Optimizer checkpoint identity mismatch")
            theta = saved["theta"].copy()
            moment = saved["moment"].copy()
            variance = saved["variance"].copy()
            trace = json.loads(str(saved["trace"]))
            for step, loading in zip(saved["trajectory_steps"], saved["trajectory_loadings"]):
                trajectory[int(step)] = loading
    requested = set(settings["save_updates"]) | {0, updates}
    q = flow.tensor(query)
    basis = flow.tensor(geometry["left"])
    with torch.no_grad():
        observed = summary(flow.tensor(observations)[None], q, settings, basis)[0]
    frame_t = flow.tensor(frame)
    center_t = flow.tensor(center)
    for iteration in range(len(trace), updates):
        started = time.monotonic()
        random = rng(root, "proposals", iteration)
        half = random.normal(size=(b // 2, *theta.shape))
        perturbation = np.concatenate([half, -half])
        proposed = scale * (theta[None] + width * perturbation)
        loading = torch.einsum("dk,bkm->bdm", frame_t, flow.tensor(proposed))

        def draw(purpose, shape):
            generator = torch.Generator(device=flow.device).manual_seed(seed(root, purpose, iteration))
            value = torch.randn((b // 2, *shape), generator=generator, device=flow.device, dtype=flow.dtype)
            return torch.cat([value, value])

        with torch.no_grad():
            latent = draw("latent", (len(observations), dimension))
            points = center_t + torch.einsum("bnm,bdm->bnd", latent, loading)
            vectors = loading[:, None].expand(-1, len(observations), -1, -1).reshape(-1, flow.dimension, dimension)
            clean, tangent = flow.push(points.reshape(-1, flow.dimension), vectors)
            normal = draw("normal", (len(observations), flow.dimension)).reshape(-1, flow.dimension)
            tangent_noise = draw("tangent", (len(observations), dimension)).reshape(-1, dimension) if tau else None
            simulated = clean + flow.tensor(flow.mean) + projected_noise(tangent, normal, tangent_noise, sigma, tau)
            if not torch.isfinite(simulated).all():
                raise ValueError("Nonfinite simulation")
            features = summary(simulated.reshape(b, len(observations), flow.dimension), q, settings, basis)
        prediction, diagnostic, _ = fixed_ridge(
            features, perturbation.reshape(b, -1), observed, settings["ridge"], settings["feature_floor"]
        )
        gradient = prediction.reshape(theta.shape) / width
        rate = settings["final_learning_rate"] + (settings["learning_rate"] - settings["final_learning_rate"]) * 0.5 * (
            1 + np.cos(np.pi * iteration / max(1, updates - 1))
        )
        moment = 0.9 * moment + 0.1 * gradient
        variance = 0.999 * variance + 0.001 * gradient**2
        theta += (
            rate
            * (moment / (1 - 0.9 ** (iteration + 1)))
            / (np.sqrt(variance / (1 - 0.999 ** (iteration + 1))) + 1e-08)
        )
        if not np.isfinite(theta).all():
            raise ValueError("Nonfinite loading update")
        current = frame @ (scale * theta)
        if np.linalg.matrix_rank(current) < dimension:
            raise ValueError("Rank-deficient fitted loading")
        if iteration + 1 in requested:
            trajectory[iteration + 1] = current.copy()
        trace.append(
            dict(
                update=iteration + 1,
                learning_rate=rate,
                score_norm=float(np.linalg.norm(gradient)),
                seconds=time.monotonic() - started,
                **diagnostic,
            )
        )
        if checkpoint is not None and ((iteration + 1) % settings["checkpoint_every"] == 0 or iteration + 1 == updates):
            steps = sorted(trajectory)
            save_arrays(
                checkpoint,
                identity=np.array(identity),
                theta=theta,
                moment=moment,
                variance=variance,
                trajectory_steps=np.array(steps),
                trajectory_loadings=np.stack([trajectory[s] for s in steps]),
                trace=np.array(json.dumps(trace)),
            )
    chart = Chart(center, frame @ (scale * theta), flow=flow)
    return (
        chart,
        dict(
            initial_loading=frame @ initial,
            trace=trace,
            sigma=sigma,
            tau=tau,
            trajectory=trajectory,
            parameter_scale=scale,
        ),
    )
