from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from .io import ROOT, digest, read_json, relative, resolve, rng

RENDERER = "cubic_bspline_2x2_v2"


def array_hash(value):
    from hashlib import sha256

    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


@lru_cache(None)
def fixed_geometry():
    return read_json(Path(__file__).with_name("fixtures.json"))


def circle_frame():
    return np.asarray(fixed_geometry()["circle_frame"])


def sphere_frame():
    return np.asarray(fixed_geometry()["sphere_frame"])


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


class ArcLengthSampler:
    def __init__(self, curve, interval, count=8193):
        self.parameters = np.linspace(*interval, count)
        speed = np.linalg.norm(curve.derivatives(self.parameters), axis=1)
        if not np.isfinite(speed).all() or np.any(speed <= 0):
            raise ValueError("Nonregular acquisition curve")
        self.lengths = np.r_[0.0, cumulative_trapezoid(speed, self.parameters)]
        self.length = float(self.lengths[-1])

    def sample(self, quantiles):
        return np.interp(np.asarray(quantiles) * self.length, self.lengths, self.parameters)


def wavy(theta, derivative=False):
    t = np.asarray(theta).reshape(-1)
    radial = np.c_[np.cos(t), np.sin(t)]
    rho = 1 + 0.3 * np.sin(3 * t)
    if derivative:
        return 0.9 * np.cos(3 * t)[:, None] * radial + rho[:, None] * np.c_[-np.sin(t), np.cos(t)]
    return rho[:, None] * radial


def project_normal(vectors, frame):
    return vectors - np.einsum("...dg,...g->...d", frame, np.einsum("...dg,...d->...g", frame, vectors))


@dataclass
class Curve:
    task: str

    def __post_init__(self):
        if self.task not in fixed_geometry()["curves"]:
            raise ValueError("Use the fixed confirmation query for the selected curve")
        values = fixed_geometry()["curves"][self.task]
        self.__dict__.update(
            {
                key: np.asarray(value) if key in {"q", "v", "phase", "rates"} and isinstance(value, list) else value
                for key, value in values.items()
            }
        )

    def points(self, parameters):
        t = np.asarray(parameters).reshape(-1)
        if self.task == "sphere_great_circle":
            return np.cos(t)[:, None] * self.q + np.sin(t)[:, None] * self.v
        if self.task.startswith("torus"):
            a = self.phase + t[:, None] * self.rates
            return np.c_[np.cos(a[:, 0]), np.sin(a[:, 0]), np.cos(a[:, 1]), np.sin(a[:, 1])] / np.sqrt(2)
        a = self.phase + t
        if self.task == "wavy_ring_r2":
            return wavy(a)
        return np.c_[np.cos(a), np.sin(a)] @ circle_frame().T

    def derivatives(self, parameters):
        t = np.asarray(parameters).reshape(-1)
        if self.task == "sphere_great_circle":
            return -np.sin(t)[:, None] * self.q + np.cos(t)[:, None] * self.v
        if self.task.startswith("torus"):
            a = self.phase + t[:, None] * self.rates
            return np.c_[
                -self.rates[0] * np.sin(a[:, 0]),
                self.rates[0] * np.cos(a[:, 0]),
                -self.rates[1] * np.sin(a[:, 1]),
                self.rates[1] * np.cos(a[:, 1]),
            ] / np.sqrt(2)
        a = self.phase + t
        if self.task == "wavy_ring_r2":
            return wavy(a, True)
        return np.c_[-np.sin(a), np.cos(a)] @ circle_frame().T

    def fitting_interval(self, radius):
        if not 0 < radius < 1:
            raise ValueError("Physical acquisition radius must be in (0,1)")
        q = self.points([0.0])[0]
        result = []
        for sign in (-1.0, 1.0):
            grid = sign * np.linspace(0.0, np.pi, 8193)
            residual = np.linalg.norm(self.points(grid) - q, axis=1) - radius
            exits = np.flatnonzero(residual >= 0.0)
            if not len(exits):
                raise ValueError("Acquisition has no resolved connected exit")
            i = exits[0]
            root = brentq(
                lambda t: np.linalg.norm(self.points([t])[0] - q) - radius, *sorted((grid[i - 1], grid[i])), xtol=1e-14
            )
            result.append(root)
        return tuple(result)


@lru_cache(64)
def cap_cdf(m, radius, resolution=32769):
    if not 1 <= m <= 5 or not 0 < radius < np.sqrt(2):
        raise ValueError("Use m=1..5 and a cap smaller than a hemisphere")
    angles = np.linspace(0, 2 * np.arcsin(radius / 2), resolution)
    mass = cumulative_trapezoid(np.sin(angles) ** (m - 1), angles, initial=0.0)
    return (angles, mass / mass[-1])


def cap_points(frame, m, radius, uniforms, directions):
    angles, cdf = cap_cdf(m, radius)
    theta = np.interp(uniforms, cdf, angles)
    omega = np.asarray(directions)[:, :m].copy()
    omega /= np.linalg.norm(omega, axis=1, keepdims=True)
    return np.cos(theta)[:, None] * frame[:, 0] + np.sin(theta)[:, None] * (omega @ frame[:, 1 : m + 1].T)


def cubic_weights(a):
    b = np.abs(a)
    weight = np.where(b < 1, (4 - 6 * b * b + 3 * b * b * b) / 6, np.where(b < 2, (2 - b) ** 3 / 6, 0.0))
    derivative = np.sign(a) * np.where(b < 1, -2 * b + 1.5 * b * b, np.where(b < 2, -0.5 * (2 - b) ** 2, 0.0))
    return (weight, derivative)


class SplineRenderer:
    version = RENDERER

    def __init__(self, image):
        image = np.asarray(image, dtype=np.float64)
        if image.shape != (28, 28) or np.min(image) < 0 or np.max(image) > 1:
            raise ValueError("Renderer requires one 28x28 [0,1] template")
        self.image = image.copy()
        row, col = np.mgrid[:28, :28]
        offsets = np.array([[-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25], [0.25, 0.25]])
        self.dx = (col.reshape(-1, 1) + offsets[:, 0] - 13.5).reshape(-1)
        self.dy = (row.reshape(-1, 1) + offsets[:, 1] - 13.5).reshape(-1)
        self.hash = digest([RENDERER, array_hash(self.image), "row-down clockwise degrees, inverse R(-theta)"])

    def render(self, angles, log_scales=None, *, derivatives=False, batch_size=96):
        angles = np.asarray(angles, dtype=np.float64).reshape(-1)
        logs = np.zeros(len(angles)) if log_scales is None else np.broadcast_to(log_scales, angles.shape)
        outputs, pushes = ([], [])
        for start in range(0, len(angles), batch_size):
            rad = np.radians(angles[start : start + batch_size])[:, None]
            scale = np.exp(-logs[start : start + batch_size])[:, None]
            sx = scale * (np.cos(rad) * self.dx + np.sin(rad) * self.dy)
            sy = scale * (-np.sin(rad) * self.dx + np.cos(rad) * self.dy)
            x, y = (sx + 13.5, sy + 13.5)
            ix = np.floor(x).astype(int)[..., None] + np.arange(-1, 3)
            iy = np.floor(y).astype(int)[..., None] + np.arange(-1, 3)
            wx, dwx = cubic_weights(x[..., None] - ix)
            wy, dwy = cubic_weights(y[..., None] - iy)
            valid = (
                (iy[..., :, None] >= 0) & (iy[..., :, None] < 28) & (ix[..., None, :] >= 0) & (ix[..., None, :] < 28)
            )
            coefficients = self.image[np.clip(iy[..., :, None], 0, 27), np.clip(ix[..., None, :], 0, 27)] * valid
            val = np.einsum("bpij,bpi,bpj->bp", coefficients, wy, wx)
            outputs.append(val.reshape(-1, 784, 4).mean(axis=2))
            if derivatives:
                gx = np.einsum("bpij,bpi,bpj->bp", coefficients, wy, dwx)
                gy = np.einsum("bpij,bpi,bpj->bp", coefficients, dwy, wx)
                dt = (gx * sy - gy * sx) * (np.pi / 180.0)
                dl = -gx * sx - gy * sy
                pushes.append(
                    np.stack([dt.reshape(-1, 784, 4).mean(axis=2), dl.reshape(-1, 784, 4).mean(axis=2)], axis=2)
                )
        if not outputs:
            return (np.empty((0, 784)), np.empty((0, 784, 2))) if derivatives else np.empty((0, 784))
        values = np.concatenate(outputs)
        return (values, np.concatenate(pushes)) if derivatives else values


@dataclass
class ImageCurve:
    renderer: SplineRenderer
    query_angle: float = 0.0
    dimension = 784
    interval = (-45.0, 45.0)

    def points(self, parameters):
        return 2 * self.renderer.render(np.asarray(parameters) + self.query_angle) - 1

    def derivatives(self, parameters):
        return 2 * self.renderer.render(np.asarray(parameters) + self.query_angle, derivatives=True)[1][:, :, 0]

    def fitting_interval(self, width):
        if not 0 < width <= 45:
            raise ValueError("Invalid angle acquisition width")
        return (-float(width), float(width))

    def provenance(self):
        return dict(renderer=RENDERER, renderer_hash=self.renderer.hash, query_angle=self.query_angle)


@dataclass
class Circle:
    phase: float = np.pi / 3
    dimension: int = 2

    def points(self, t):
        a = np.asarray(t).reshape(-1) + self.phase
        return np.c_[np.cos(a), np.sin(a)]

    def derivatives(self, t):
        a = np.asarray(t).reshape(-1) + self.phase
        return np.c_[-np.sin(a), np.cos(a)]

    def fitting_interval(self, radius):
        if not 0 < radius < 2:
            raise ValueError("Circle radius must lie in (0,2)")
        extent = 2 * np.arcsin(radius / 2)
        return (-extent, extent)


@lru_cache(12)
def arrays(path):
    with np.load(resolve(path), allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


@lru_cache(32)
def mnist_acquisition(image_bytes, radius, query_angle=-10.0):
    image = np.frombuffer(image_bytes, dtype=np.float64).reshape(28, 28)
    truth = ImageCurve(SplineRenderer(image), query_angle)
    return truth, ArcLengthSampler(truth, (-radius, radius))


def cases(settings):
    result = []
    grid = settings.get("grid", {})
    conditions = [
        dict(condition, **dict(zip(grid, values)))
        for condition in settings["conditions"]
        for values in product(*grid.values())
    ]
    for condition in conditions:
        for query in settings["queries"]:
            for repeat in range(settings["repeats"]):
                meta = dict(condition, query_id=str(query), repeat=repeat)
                meta.setdefault("count", 32)
                meta.setdefault("dimension", 1)
                meta.setdefault("radius", 0.4)
                meta["condition"] = digest(
                    {k: v for k, v in condition.items() if k not in {"training_seed", "observation_repeat"}}
                )[:12]
                if settings["dataset"] == "curves":
                    meta["task"] = str(query)
                if settings["dataset"] == "mnist":
                    meta["setup"] = str(query).split(":")[1]
                meta["case_id"] = digest(meta)[:16]
                result.append(meta)
    return result


def select_cases(settings, *, panel=None, pilot=False, case_ids=None):
    declared = cases(settings)
    fields = set().union(*(case.keys() for case in declared))
    panels = settings.get("panels", {})
    if panel and panel not in panels:
        raise ValueError("Unknown panel: " + panel)
    if pilot and settings.get("pilot"):
        raise ValueError("Put pilot filters in each panel, not at study level")
    if pilot and panel is None and panels:
        if len(panels) > 1:
            raise ValueError("Choose --panel for a pilot: " + ", ".join(panels))
        panel = next(iter(panels))
    definition = panels.get(panel, {})
    unknown = set(definition.get("where", {})) - fields - {"metric", "view", "update", "method"}
    if unknown:
        raise ValueError("Unknown panel filter fields: " + ", ".join(sorted(unknown)))
    where = {key: value for key, value in definition.get("where", {}).items() if key in fields}

    def matching(case, filters):
        for key, value in filters.items():
            if key not in fields:
                raise ValueError("Unknown case selection field: " + key)
            allowed = value if isinstance(value, list) else [value]
            actual = case.get(key)
            if key == "query_id":
                allowed = [str(item) for item in allowed]
            if actual not in allowed:
                return False
        return True

    declared = [case for case in declared if matching(case, where)]
    filters = definition.get("pilot", {}) if pilot else {}
    selected = [case for case in declared if matching(case, filters)]
    if case_ids is not None:
        requested = set(case_ids)
        if len(requested) != len(case_ids):
            raise ValueError("Duplicate requested case ID")
        selected = [case for case in selected if case["case_id"] in requested]
        if {case["case_id"] for case in selected} != requested:
            raise ValueError("Unknown case ID or case outside the selected panel")
    if not selected:
        raise ValueError("No cases match the selected panel/pilot")
    return declared, selected


def model_path(settings, case):
    dataset = settings["dataset"]
    query = case["query_id"]
    if "checkpoint" in case:
        return resolve(f"data/wavy_ring_training/seed_{case['training_seed']}/raw_{int(case['checkpoint']):05d}.pt")
    if dataset == "mnist":
        identity, setup = query.split(":")
        key = f"id{identity}_{setup}" if setup != "identities10_rotation" else "shared10_identities10_rotation"
        return resolve(f"data/mnist/flows/{key}/flow.pt")
    if dataset == "curves":
        parent = {
            "circle_r3": "circle",
            "wavy_ring_r2": "wavy_ring",
            "sphere_great_circle": "sphere",
            "torus_coordinate": "torus",
            "torus_mixed_12": "torus",
        }[query]
        return resolve(f"data/curves/{parent}/flow.pt")
    return resolve(settings["model"]["path"])


def _curve_data(truth, case, settings):
    root = settings["seed"]
    n = case["count"]
    repeat = case.get("observation_repeat", case["repeat"])
    d = truth.dimension
    random = rng(root, "acquisition", case["query_id"], repeat)
    maximum = max((c.get("count", 32) for c in settings["conditions"]))
    quantiles = random.uniform(size=maximum)
    interval = truth.fitting_interval(case["radius"])
    sampler = ArcLengthSampler(truth, interval)
    clean = truth.points(sampler.sample(quantiles[:n]))
    tangent = unit(truth.derivatives(sampler.sample(quantiles[:n])))[:, :, None]
    epsilon = rng(root, "observation_noise", case["query_id"], repeat).normal(size=(maximum, d))[:n]
    sd = case.get("noise_sd", settings.get("noise_sd", 0.075))
    observed = clean + sd * project_normal(epsilon, tangent)
    return (observed, truth.points([0])[0], dict(kind="curve", truth=truth, interval=interval))


def prepare_case(settings, case):
    dataset = settings["dataset"]
    root = settings["seed"]
    query = case["query_id"]
    n = case["count"]
    m = case["dimension"]
    radius = case["radius"]
    repeat = case.get("observation_repeat", case["repeat"])
    if dataset == "circle2d":
        truth = Circle()
        random = rng(root, "pool", repeat)
        angle = random.uniform(0, 2 * np.pi, settings.get("pool_size", 3000))
        sd = case.get("noise_sd", settings.get("noise_sd", 0.05))
        pool = (1 + sd * random.normal(size=len(angle)))[:, None] * np.c_[np.cos(angle), np.sin(angle)]
        anchor = truth.points([0])[0]
        priority = rng(root, "priorities", repeat).uniform(size=len(pool))
        eligible = np.flatnonzero(np.linalg.norm(pool - anchor, axis=1) <= radius)
        ids = eligible[np.argsort(priority[eligible])[:n]]
        if len(ids) < n:
            raise ValueError("Insufficient observations in acquisition ball")
        return (
            pool[ids],
            anchor,
            dict(kind="curve", truth=truth, interval=truth.fitting_interval(radius), support_ids=ids),
        )
    if dataset == "curves":
        return _curve_data(Curve(query), case, settings)
    if dataset == "spheres":
        frame = sphere_frame()
        random = rng(root, "sphere", repeat)
        maximum = max((c.get("count", 64) for c in settings["conditions"]))
        clean = cap_points(frame, m, radius, random.uniform(size=maximum), random.normal(size=(maximum, 5)))[:n]
        epsilon = random.normal(size=(maximum, 6))[:n]
        basis = frame[:, : m + 1]
        normal = epsilon - epsilon @ basis @ basis.T + (epsilon * clean).sum(1)[:, None] * clean
        sd = case.get("noise_sd", settings.get("noise_sd", 0.075)) / np.sqrt(6 - m)
        return (clean + sd * normal, frame[:, 0], dict(kind="sphere", frame=frame))
    if dataset == "mnist":
        identity, setup = query.split(":")
        bank = arrays("data/mnist/templates.npz")
        ids = bank["ids"]
        image = bank["images"][np.flatnonzero(ids == int(identity))[0]]
        truth, sampler = mnist_acquisition(
            (image.astype(float) / 255).tobytes(), radius, case.get("query_angle", -10.0)
        )
        maximum = max((c.get("count", 10) for c in settings["conditions"]))
        quantiles = rng(root, "mnist_support", identity, repeat).uniform(size=maximum)
        observed = truth.points(sampler.sample(quantiles[:n]))
        sd = case.get("noise_sd", 0.0)
        observed += 2 * sd * rng(root, "mnist_noise", identity, repeat).normal(size=(maximum, 784))[:n]
        anchor = truth.points([0])[0]
        scoring = float(np.linalg.norm(truth.points([-radius, radius]) - anchor, axis=1).min())
        return (observed, anchor, dict(kind="curve", truth=truth, interval=(-radius, radius), scoring_radius=scoring))
    if dataset in {"frey_faces", "head_turning"}:
        a = int(query)
        if dataset == "frey_faces":
            bank = arrays("data/frey_faces/faces.npz")
            values = bank["values"]
            coordinates = bank["coordinates"][:, :32]
        else:
            bank = arrays("data/head_turning/faces.npz")
            values = bank["values"]
            coordinates = bank["coordinates"]
        roles = bank["roles"]
        anchor = values[a]
        if roles[a] != "global_train":
            raise ValueError("Query must belong to global training")
        support = np.flatnonzero(roles == "support")
        target_role = "development_targets" if settings.get("data_role") == "development" else "confirmation_targets"
        targets = np.flatnonzero(roles == target_role)
        distance = np.linalg.norm(coordinates[support] - coordinates[a], axis=1)
        order = np.argsort(distance, kind="stable")
        r0 = float(distance[order[63]])
        eligible = support[order[:64]] if case.get("family") != "radius" else support[distance <= radius * r0]
        priority = rng(root, "face_support", query, repeat).uniform(size=len(values))
        ids = eligible[np.argsort(priority[eligible])[:n]]
        target_ids = targets[
            np.argsort(np.linalg.norm(coordinates[targets] - coordinates[a], axis=1), kind="stable")[:8]
        ]
        if len(ids) != n or set(ids) & set(target_ids):
            raise ValueError("Invalid support/target roles")
        return (
            values[ids],
            anchor,
            dict(
                kind="image",
                targets=values[target_ids],
                target_ids=target_ids,
                support_ids=ids,
                pixel_scale=bank.get("pixel_scale", np.array(2.0)).item(),
            ),
        )
    if dataset == "coil20":
        bank = arrays("data/coil20/images.npz")
        values = bank["values"]
        a = int(query)
        displacement = lambda ids: ((np.asarray(ids) - a) * 5 + 180) % 360 - 180
        train = np.arange(0, 72, 2)
        delta = displacement(train)
        pool = train[(np.abs(delta) > 0) & (np.abs(delta) <= radius)]
        negative = pool[(displacement(pool) < 0) & (displacement(pool) > -radius)]
        positive = pool[(displacement(pool) > 0) & (displacement(pool) < radius)]
        random = rng(root, "coil_support", query, radius, repeat)
        ids = np.array(
            [(a - int(radius / 5)) % 72, random.choice(negative), random.choice(positive), (a + int(radius / 5)) % 72],
            int,
        )
        test = np.arange(3 if settings.get("data_role") == "development" else 1, 72, 4)
        target_ids = test[(abs(displacement(test)) > 0) & (abs(displacement(test)) <= radius)]
        anchor = values[a]
        domain_radius = 1.5 * float(np.linalg.norm(values[pool] - anchor, axis=1).max())
        return (
            values[ids],
            anchor,
            dict(
                kind="image",
                targets=values[target_ids],
                target_ids=target_ids,
                support_ids=ids,
                pixel_scale=1.0,
                domain_radius=domain_radius,
            ),
        )
    if dataset == "double_ring":
        random = rng(root, "rings", repeat)
        angle = random.uniform(0, 2 * np.pi, n)
        radii = random.choice([0.6, 1.2], n) + random.normal(0, settings.get("noise_sd", 0.03), n)
        values = radii[:, None] * np.c_[np.cos(angle), np.sin(angle)]
        return (values, np.array([0.6, 0.0]), dict(kind="display", points=values))
    raise ValueError("Unknown dataset: " + dataset)


def training_samples(settings, case, *, validation=False):
    dataset = settings["dataset"]
    config = settings["training"]
    size = int(config["validation_count"] if validation else config["count"])
    data_key = "wavy_ring_training" if "checkpoint" in case else relative(model_path(settings, case))
    random = rng(settings["seed"], "global_validation" if validation else "global_training", data_key)
    if dataset in {"frey_faces", "head_turning"}:
        bank = arrays(f"data/{dataset}/faces.npz")
        role = "global_validation" if validation else "global_train"
        values = bank["values"][bank["roles"] == role]
        return values if len(values) <= size else values[random.permutation(len(values))[:size]]
    if dataset == "coil20":
        values = arrays("data/coil20/images.npz")["values"]
        return values[np.arange(3, 72, 4) if validation else np.arange(0, 72, 2)]
    if dataset == "mnist":
        identity, setup = case["query_id"].split(":")
        bank = arrays("data/mnist/templates.npz")
        chosen = bank["ids"] if setup == "identities10_rotation" else np.array([int(identity)])
        identity_draw = random.choice(chosen, size)
        angles = random.uniform(-60, 60, size)
        widths = random.uniform(-0.2, 0.2, size) if setup == "rotation_width" else np.zeros(size)
        values = np.empty((size, 784))
        for i in chosen:
            mask = identity_draw == i
            image = bank["images"][np.flatnonzero(bank["ids"] == i)[0]]
            values[mask] = 2 * SplineRenderer(image / 255.0).render(angles[mask], widths[mask]) - 1
        return values
    angle = random.uniform(0, 2 * np.pi, size)
    if dataset == "double_ring":
        radii = random.choice([0.6, 1.2], size) + random.normal(0, 0.03, size)
        return radii[:, None] * np.c_[np.cos(angle), np.sin(angle)]
    if dataset == "circle2d":
        return (1 + random.normal(0, config["target_noise"], size))[:, None] * np.c_[np.cos(angle), np.sin(angle)]
    if dataset == "spheres" or case["query_id"] == "sphere_great_circle":
        d = 6 if dataset == "spheres" else 3
        values = unit(random.normal(size=(size, d)))
    elif case["query_id"].startswith("torus"):
        a = random.uniform(0, 2 * np.pi, (size, 2))
        values = np.c_[np.cos(a[:, 0]), np.sin(a[:, 0]), np.cos(a[:, 1]), np.sin(a[:, 1])] / np.sqrt(2)
    else:
        truth = Curve(case["query_id"])
        values = truth.points(angle)
    return values + config["target_noise"] * random.normal(size=values.shape)


def input_paths(settings):
    paths = [Path(__file__).with_name("fixtures.json")]
    dataset = settings["dataset"]
    name = {
        "mnist": "mnist/templates.npz",
        "frey_faces": "frey_faces/faces.npz",
        "head_turning": "head_turning/faces.npz",
        "coil20": "coil20/images.npz",
    }.get(dataset)
    if name is not None:
        paths.append(ROOT / "data" / name)
    return paths
