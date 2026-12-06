import copy
import math
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, svds
from torch import nn


def require(condition, message):
    if not condition:
        raise ValueError(message)


def linear_jvp(layers, x, v):
    for layer in layers:
        if isinstance(layer, nn.Linear):
            x = layer(x)
            if v is not None:
                v = torch.einsum("oi,nim->nom", layer.weight, v)
        elif isinstance(layer, nn.SiLU):
            sigmoid = torch.sigmoid(x)
            if v is not None:
                v = v * (sigmoid + x * sigmoid * (1 - sigmoid))[..., None]
            x = x * sigmoid
        else:
            raise TypeError(type(layer).__name__)
    return (x, v)


class VelocityField(nn.Module):
    def __init__(self, dimension: int, hidden_dim: int):
        super().__init__()
        self.dimension = int(dimension)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(dimension + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dimension),
        )

    def forward(self, z: torch.Tensor, t: torch.Tensor | float) -> torch.Tensor:
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=z.dtype, device=z.device)
        if t.ndim == 0:
            t = t.expand(len(z), 1)
        elif t.ndim == 1:
            t = t[:, None]
        return self.net(torch.cat([z, t], dim=-1))

    def value_jvp(self, z, t, vectors=None):
        if not torch.is_tensor(t):
            t = z.new_full((len(z), 1), float(t))
        if t.ndim == 0:
            t = t.expand(len(z), 1)
        v = None if vectors is None else torch.cat([vectors, vectors.new_zeros((len(z), 1, vectors.shape[-1]))], 1)
        return linear_jvp(self.net, torch.cat([z, t], 1), v)


def time_embedding(t, dimension):
    half = dimension // 2
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=t.dtype, device=t.device) / max(half - 1, 1))
    arguments = t.reshape(-1, 1) * 1000.0 * frequencies[None]
    return torch.cat([torch.sin(arguments), torch.cos(arguments)], dim=-1)


class NegativeCoefficient(nn.Module):
    def forward(self, value):
        return -20.0 * torch.sigmoid(value)


class ImageVelocity(nn.Module):
    correction_bound = 32.0

    def __init__(self, dimension=784, hidden_dim=784, time_dim=64):
        super().__init__()
        require(
            dimension == 784 and hidden_dim >= dimension and (time_dim == 64),
            "The image field must consume and return every pixel",
        )
        self.dimension, self.time_dim = (int(dimension), int(time_dim))
        self.correction = nn.Sequential(
            nn.Linear(dimension + time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dimension),
        )
        self.skip = nn.Sequential(nn.Linear(time_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        nn.init.zeros_(self.skip[-1].weight)
        nn.init.constant_(self.skip[-1].bias, math.log(0.05 / 0.95))
        self.skip = nn.Sequential(self.skip, NegativeCoefficient())

    def forward(self, z, t):
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=z.dtype, device=z.device)
        if t.ndim == 0:
            t = t.expand(len(z), 1)
        elif t.ndim == 1:
            t = t[:, None]
        embedding = time_embedding(t / 32.0, self.time_dim)
        correction = self.correction(torch.cat((z, embedding), dim=-1))
        return self.skip(embedding) * z + 32.0 * torch.tanh(correction / 32.0)

    def value_jvp(self, z, t, vectors=None):
        if not torch.is_tensor(t):
            t = z.new_full((len(z), 1), float(t))
        if t.ndim == 0:
            t = t.expand(len(z), 1)
        embedding = time_embedding(t / 32.0, self.time_dim)
        v = (
            None
            if vectors is None
            else torch.cat([vectors, vectors.new_zeros((len(z), self.time_dim, vectors.shape[-1]))], 1)
        )
        correction, push = linear_jvp(self.correction, torch.cat([z, embedding], 1), v)
        coefficient = self.skip(embedding)
        value = coefficient * z + 32 * torch.tanh(correction / 32)
        tangent = (
            None
            if vectors is None
            else coefficient[..., None] * vectors + (1 - torch.tanh(correction / 32).square())[..., None] * push
        )
        return (value, tangent)


class SignalVelocity(nn.Module):
    def __init__(self, std, hidden, affine_base=True):
        super().__init__()
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.affine_base = bool(affine_base)
        rank = len(std)
        self.layers = nn.ModuleList([nn.Linear(rank + 5, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, rank)])
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def scales(self):
        return self.std

    def value_jvp(self, z, t, vectors=None):
        if not torch.is_tensor(t):
            t = torch.full((len(z), 1), float(t), dtype=z.dtype, device=z.device)
        if t.ndim == 0:
            t = t.expand(len(z), 1)
        std = self.scales()
        scale = 1 + t * (std - 1) if self.affine_base else torch.ones_like(z)
        rate = (std - 1) / scale if self.affine_base else torch.zeros_like(z)
        features = torch.cat(
            [t, torch.sin(math.pi * t), torch.cos(math.pi * t), torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)],
            dim=1,
        )
        x = torch.cat([z / scale, features], dim=1)
        v = None
        if vectors is not None:
            v = torch.cat([vectors / scale[..., None], vectors.new_zeros((len(z), 5, vectors.shape[-1]))], dim=1)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if v is not None:
                v = torch.einsum("oi,nim->nom", layer.weight, v)
            if i < len(self.layers) - 1:
                sigmoid = torch.sigmoid(x)
                if v is not None:
                    v = v * (sigmoid + x * sigmoid * (1 - sigmoid))[..., None]
                x = x * sigmoid
        gain = std.sqrt()
        return (rate * z + x * gain, None if v is None else rate[..., None] * vectors + v * gain[None, :, None])

    def forward(self, z, t):
        return self.value_jvp(z, t)[0]


class PixelVelocity(SignalVelocity):
    """A dense pixel field with an optional learned positive scalar skip scale."""

    def __init__(self, dimension, scale, hidden, learn_scale=False):
        super().__init__(np.full(dimension, scale), hidden, True)
        if learn_scale:
            self.log_affine_scale = nn.Parameter(torch.tensor(float(np.log(scale)), dtype=torch.float32))

    def scales(self):
        if hasattr(self, "log_affine_scale"):
            return self.log_affine_scale.exp().expand_as(self.std)
        return self.std


def build_model(config):
    kind = config["architecture"]
    d = config["dimension"]
    hidden = config["hidden_dim"]
    if kind == "mlp":
        return VelocityField(d, hidden)
    if kind == "mnist":
        return ImageVelocity(d, hidden, config.get("time_dim", 64))
    if kind == "pixel":
        return PixelVelocity(d, 1.0, hidden, config.get("learn_scale", False))
    if kind == "signal":
        return SignalVelocity(np.ones(d), hidden, config.get("affine_base", True))
    raise ValueError("Unknown architecture: " + kind)


def integrate(model, z, grid, vectors=None, *, field=None):
    """RK4 integration of points and, optionally, tangent vectors."""
    forward = model if field is None else lambda z, t: field(z, t)[0]
    push = model.value_jvp if field is None else field
    for left, right in zip(grid[:-1], grid[1:]):
        step = float(right - left)
        mid = float((left + right) / 2)
        if vectors is None:
            a = forward(z, float(left))
            b = forward(z + step * a / 2, mid)
            c = forward(z + step * b / 2, mid)
            d = forward(z + step * c, float(right))
            z = z + step * (a + 2 * b + 2 * c + d) / 6
        else:
            a, da = push(z, float(left), vectors)
            b, db = push(z + step * a / 2, mid, vectors + step * da / 2)
            c, dc = push(z + step * b / 2, mid, vectors + step * db / 2)
            d, dd = push(z + step * c, float(right), vectors + step * dc)
            z = z + step * (a + 2 * b + 2 * c + d) / 6
            vectors = vectors + step * (da + 2 * db + 2 * dc + dd) / 6
    return (z, vectors)


def pixel_factors(model):
    if not isinstance(model, PixelVelocity) or not model.affine_base:
        return None
    first, _, last = model.layers
    scales = model.scales()
    if len(scales) <= last.weight.shape[1] + 1 or not torch.all(scales == scales[0]):
        return None
    basis = torch.cat([last.weight, last.bias[:, None]], 1)
    return (basis, first.weight[:, : len(scales)] @ basis)


def integrate_pixel(model, z, grid, vectors, factors):
    C, B = factors
    first, hidden, last = model.layers
    d = z.shape[1]
    rank = C.shape[1]
    projection = z @ first.weight[:, :d].T
    projected_vectors = None if vectors is None else torch.einsum("hd,ndm->nhm", first.weight[:, :d], vectors)
    state = z.new_zeros((len(z), rank + 1))
    state[:, 0] = 1
    sensitivity = None if vectors is None else z.new_zeros((len(z), rank + 1, vectors.shape[-1]))
    std = model.scales()[0]
    gain = std.sqrt()

    def field(value, t, v=None):
        a, b = (value[:, :1], value[:, 1:])
        t = z.new_full((len(z), 1), float(t))
        scale = 1 + t * (std - 1)
        rate = (std - 1) / scale
        features = torch.cat(
            [t, torch.sin(math.pi * t), torch.cos(math.pi * t), torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)],
            1,
        )
        x = (a * projection + b @ B.T) / scale + features @ first.weight[:, d:].T + first.bias
        dx = None
        if v is not None:
            dx = (
                v[:, :1] * projection[:, :, None]
                + a[:, :, None] * projected_vectors
                + torch.einsum("hr,nrm->nhm", B, v[:, 1:])
            ) / scale[:, :, None]
        sigmoid = torch.sigmoid(x)
        if dx is not None:
            dx = dx * (sigmoid + x * sigmoid * (1 - sigmoid))[:, :, None]
        x = x * sigmoid
        x = hidden(x)
        if dx is not None:
            dx = torch.einsum("oi,nim->nom", hidden.weight, dx)
        sigmoid = torch.sigmoid(x)
        if dx is not None:
            dx = dx * (sigmoid + x * sigmoid * (1 - sigmoid))[:, :, None]
        x = x * sigmoid
        derivative = rate * value + gain * torch.cat([torch.zeros_like(a), x, torch.ones_like(a)], 1)
        tangent = (
            None
            if dx is None
            else rate[:, :, None] * v
            + gain * torch.cat([torch.zeros_like(v[:, :1]), dx, torch.zeros_like(v[:, :1])], 1)
        )
        return (derivative, tangent)

    final, tangent = integrate(model, state, grid, sensitivity, field=field)
    output = final[:, :1] * z + final[:, 1:] @ C.T
    pushed = (
        None
        if tangent is None
        else final[:, :1, None] * vectors
        + tangent[:, :1] * z[:, :, None]
        + torch.einsum("dr,nrm->ndm", C, tangent[:, 1:])
    )
    return (output, pushed)


class Flow:
    def __init__(self, model, config, mean=None, *, device="cpu", dtype="float64", steps=None, batch_size=4096):
        self.config = dict(config)
        self.dimension = int(config["dimension"])
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        self.model = model.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.mean = np.zeros(self.dimension) if mean is None else np.asarray(mean, dtype=float)
        self.steps = int(steps or config.get("steps", 64))
        self.batch_size = int(batch_size)
        self.pixel_factors = pixel_factors(self.model)
        self.grid = np.linspace(0, 1, self.steps + 1)
        if config.get("grid") == "cosine":
            self.grid = 0.5 * (1 - np.cos(np.pi * self.grid))
        if self.mean.shape != (self.dimension,) or self.steps < 1:
            raise ValueError("Invalid flow dimensions/steps")

    def tensor(self, value):
        if isinstance(value, np.ndarray) and (not value.flags.writeable):
            value = value.copy()
        return torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def push(self, points, vectors=None, *, reverse=False):
        if len(points) == 0:
            return (points, vectors)
        outputs = []
        pushes = []
        grid = self.grid[::-1] if reverse else self.grid
        for start in range(0, len(points), self.batch_size):
            v = None if vectors is None else vectors[start : start + self.batch_size]
            batch = points[start : start + self.batch_size]
            if self.pixel_factors is None:
                value, tangent = integrate(self.model, batch, grid, v)
            else:
                value, tangent = integrate_pixel(self.model, batch, grid, v, self.pixel_factors)
            outputs.append(value)
            if tangent is not None:
                pushes.append(tangent)
        return (torch.cat(outputs), None if vectors is None else torch.cat(pushes))

    def forward_torch(self, points):
        return self.push(points)[0] + self.tensor(self.mean)

    def forward(self, points):
        x = np.asarray(points)
        one = x.ndim == 1
        with torch.no_grad():
            result = self.forward_torch(self.tensor(np.atleast_2d(x))).cpu().numpy()
        return result[0] if one else result

    def jvp(self, points, vectors):
        x = np.asarray(points)
        v = np.asarray(vectors)
        one = x.ndim == 1
        if one:
            x = x[None]
            v = v[None] if v.ndim == 2 else v[None, :, None]
        elif v.ndim == 2:
            v = v[:, :, None]
        with torch.no_grad():
            result = self.push(self.tensor(x), self.tensor(v))[1].cpu().numpy()
        return result[0] if one else result

    def inverse(self, points, *, tolerance=None, iterations=10):
        if self.pixel_factors is not None and self.dtype == torch.float32:
            return self.refined(factor=1).inverse(points, tolerance=tolerance, iterations=iterations)
        x = np.asarray(points)
        one = x.ndim == 1
        y = np.atleast_2d(x)
        tolerance = tolerance or (1e-08 if self.dtype == torch.float64 else 5e-05)
        with torch.no_grad():
            initial = self.push(self.tensor(y - self.mean), reverse=True)[0].cpu().numpy()
        z = initial.copy()
        for _ in range(iterations + 1):
            residual = self.forward(z) - y
            error = np.max(np.abs(residual), axis=1)
            good = error <= tolerance * np.maximum(1, np.max(np.abs(y), axis=1))
            if good.all():
                return z[0] if one else z
            if _ == iterations:
                break
            bad = np.flatnonzero(~good)
            if self.dimension <= 32:
                for index in bad:
                    jac = self.jvp(z[index], np.eye(self.dimension))
                    z[index] -= np.linalg.solve(jac, residual[index])
            else:
                with torch.no_grad():
                    corrected = (
                        self.push(self.tensor(y[bad] - residual[bad] - self.mean), reverse=True)[0].cpu().numpy()
                    )
                z[bad] += corrected - initial[bad]
        raise ValueError(f"Inverse round trip unresolved: maximum residual {float(error.max()):.6g}")

    def frame(self, query, rank, *, seed=0, dense_limit=1024):
        d = self.dimension
        rank = min(int(rank), d)
        if rank < 1:
            raise ValueError("Positive loading rank required")
        center = self.inverse(query)
        derivative = self if self.dtype == torch.float64 else self.refined(factor=1)
        if d <= dense_limit:
            jacobian = derivative.jvp(center, np.eye(d))
            left, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
            left, singular, right = (left[:, :rank], singular[:rank], vt[:rank].T)
            residual = max(
                np.max(np.linalg.norm(jacobian @ right - left * singular, axis=0) / singular),
                np.max(np.linalg.norm(jacobian.T @ left - right * singular, axis=0) / singular),
            )
        else:
            with torch.enable_grad():
                _, pullback = torch.func.vjp(
                    lambda value: derivative.forward_torch(value[None])[0], derivative.tensor(center)
                )

            def transpose(vectors):
                with torch.enable_grad():
                    value = derivative.tensor(np.asarray(vectors))
                    if value.ndim == 1:
                        result = pullback(value)[0]
                    else:
                        result = torch.vmap(lambda vector: pullback(vector)[0])(value.T).T
                    return result.detach().cpu().numpy()

            operator = LinearOperator(
                (d, d),
                dtype=np.float64,
                matvec=lambda vector: derivative.jvp(center, np.asarray(vector).reshape(d, -1))[:, 0],
                matmat=lambda vectors: derivative.jvp(center, vectors),
                rmatvec=transpose,
                rmatmat=transpose,
            )
            left, singular, vt = svds(
                operator,
                k=rank,
                solver="propack",
                tol=1e-06,
                maxiter=min(d, max(256, 8 * rank)),
                rng=np.random.default_rng(seed),
            )
            order = np.argsort(singular)[::-1]
            left, singular, right = (left[:, order], singular[order], vt[order].T)
            residual = max(
                np.max(np.linalg.norm(operator.matmat(right) - left * singular, axis=0) / singular),
                np.max(np.linalg.norm(transpose(left) - right * singular, axis=0) / singular),
            )
        if not np.isfinite(singular).all() or singular.min() <= 0 or (not np.isfinite(residual)) or (residual > 0.0001):
            raise ValueError("Jacobian singular frame failed per-direction residual qualification")
        return dict(center=center, left=left, singular=singular, right=right, svd_relative_residual=np.array(residual))

    def refined(self, factor=2):
        return Flow(
            copy.deepcopy(self.model),
            self.config,
            self.mean,
            device=str(self.device),
            dtype="float64",
            steps=self.steps * factor,
            batch_size=self.batch_size,
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(
            dict(
                format="fsm-flow-v2",
                config=dict(self.config, steps=self.steps),
                mean=self.mean,
                model=self.model.cpu().state_dict(),
            ),
            temporary,
        )
        temporary.replace(path)
        self.model.to(self.device)


def load_flow(path, *, device="cpu", dtype="float64", steps=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != "fsm-flow-v2":
        raise ValueError("Expected an fsm-flow-v2 checkpoint")
    model = build_model(state["config"]).to(dtype=getattr(torch, dtype))
    model.load_state_dict(state["model"])
    return Flow(model, state["config"], state["mean"], device=device, dtype=dtype, steps=steps)
