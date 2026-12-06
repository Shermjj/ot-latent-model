import numpy as np
import pytest
import torch
from scipy.linalg import expm
from scipy.stats import multivariate_normal

from ot_latent_model.baselines import fit_baseline
from ot_latent_model.evaluation import curve_metric, likelihood, segment_distances, sphere_metric
from ot_latent_model.flows import Flow, ImageVelocity, PixelVelocity, VelocityField, load_flow
from ot_latent_model.fsm import fit_fsm, fixed_ridge, loading_start, noise_scales
from ot_latent_model.geometry import Chart
from ot_latent_model.io import ROOT, read_json

DEFAULTS = read_json(ROOT / "ot_latent_model/defaults.json")


def identity_flow(d=2):
    model = VelocityField(d, 4)
    for parameter in model.parameters():
        parameter.data.zero_()
    return Flow(model, dict(architecture="mlp", dimension=d, hidden_dim=4, steps=2), dtype="float64")


def test_local_pca_initializer_recovers_data_tangent_through_query_jacobian():
    matrix = np.array([[2.0, 0.3, 0], [0, 0.5, 0.2], [0.1, 0, 1.5]])
    left, singular, vt = np.linalg.svd(matrix)
    geometry = dict(left=left, singular=singular, right=vt.T, center=np.zeros(3))
    tangent = np.linalg.qr(np.array([[1.0, 0], [0, 1], [1, 1]]))[0]
    coordinates = np.array([[2.0, 0], [-2, 0], [0, 1], [0, -1], [1, 1], [-1, -1]])
    observations = coordinates @ tangent.T
    settings = dict(DEFAULTS["fsm"], initialization="local_pca", seed=123)
    initial, scale, _, _ = loading_start(observations, np.zeros(3), None, geometry, 2, settings)
    mapped = np.linalg.qr(matrix @ geometry["right"] @ initial)[0]
    np.testing.assert_allclose(mapped @ mapped.T, tangent @ tangent.T, atol=1e-12)
    assert scale > 0 and np.linalg.matrix_rank(initial) == 2


def test_local_pca_initializer_rejects_tangent_outside_loading_frame():
    geometry = dict(left=np.eye(3)[:, :1], singular=np.ones(1), right=np.eye(3)[:, :1])
    observations = np.array([[0.0, 1, 0], [0, -1, 0], [0, 2, 0], [0, -2, 0]])
    settings = dict(DEFAULTS["fsm"], initialization="local_pca", seed=123)
    with pytest.raises(ValueError, match="PCA initializer is unresolved"):
        loading_start(observations, np.zeros(3), None, geometry, 1, settings)


class LinearField(torch.nn.Module):
    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("matrix", torch.tensor(matrix, dtype=torch.float64))

    def forward(self, x, t):
        return x @ self.matrix.T

    def value_jvp(self, x, t, vectors=None):
        return self.forward(x, t), None if vectors is None else torch.einsum("ij,njm->nim", self.matrix, vectors)


def test_tangent_error_matches_known_principal_angle():
    from ot_latent_model.evaluation import tangent_errors

    truth = np.eye(3)[:, :2]
    estimate = np.array([[np.sqrt(3) / 2, 0], [0, 1], [0.5, 0]])
    angle, projector = tangent_errors(estimate, truth)
    assert angle == pytest.approx(30.0)
    assert projector == pytest.approx(0.5)


@pytest.mark.parametrize(
    "estimate",
    [
        np.zeros((3, 2)),
        np.array([[1.0, 1.0], [0, 0], [0, 0]]),
        np.array([[1.0, 0], [0, 1e-15], [0, 0]]),
        np.full((3, 2), np.nan),
    ],
)
def test_tangent_error_rejects_unresolved_rank_or_nonfinite_values(estimate):
    from ot_latent_model.evaluation import tangent_errors

    with pytest.raises(ValueError):
        tangent_errors(estimate, np.eye(3)[:, :2])


def test_sphere_surface_failure_preserves_qualified_tangent(monkeypatch):
    from ot_latent_model import evaluation

    frame = np.eye(3)
    chart = Chart(frame[:, 0], frame[:, 1:2])

    def unresolved(*args):
        raise ValueError("Surface-volume quadrature unresolved")

    monkeypatch.setattr(evaluation, "sphere_metric", unresolved)
    rows, _ = evaluation.evaluate(chart, dict(kind="sphere", frame=frame), frame[:, 0], {}, DEFAULTS)
    scores = {row["metric"]: row for row in rows}
    assert not scores["normalized_set_rms"]["available"]
    assert scores["tangent_projector"]["available"]
    assert scores["tangent_projector"]["value"] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend check")
def test_small_chart_scoring_uses_cpu_without_mutating_fitting_flow(monkeypatch):
    from ot_latent_model import evaluation

    base = identity_flow(3)
    flow = Flow(base.model, base.config, device="cuda", dtype="float64", steps=2)
    frame = np.eye(3)
    chart = Chart(frame[:, 0], frame[:, 1:2], flow=flow)
    devices = []

    def surface(current, *args):
        devices.append(current.flow.device.type)
        return 0.2, {}

    monkeypatch.setattr(evaluation, "sphere_metric", surface)
    rows, _ = evaluation.evaluate(chart, dict(kind="sphere", frame=frame), frame[:, 0], {}, DEFAULTS)
    assert devices == ["cpu", "cpu"]
    assert all(row["available"] and row["diagnostics"]["evaluation_device"] == "cpu" for row in rows)
    assert flow.device.type == "cuda" and next(flow.model.parameters()).device.type == "cuda"


def test_sphere_tangent_requires_flow_integration_agreement(monkeypatch):
    from ot_latent_model import evaluation

    matrix = np.array([[0.0, -3.0, 0], [3.0, 0, 0], [0, 0, 0]])
    flow = Flow(LinearField(matrix), dict(architecture="mlp", dimension=3, hidden_dim=4), steps=1)
    frame = np.eye(3)[:, [2, 0, 1]]
    chart = Chart(frame[:, 0], frame[:, 1:2], flow=flow)
    monkeypatch.setattr(evaluation, "sphere_metric", lambda *args: (0.2, {}))
    rows, _ = evaluation.evaluate(chart, dict(kind="sphere", frame=frame), frame[:, 0], {}, DEFAULTS)
    scores = {row["metric"]: row for row in rows}
    assert scores["normalized_set_rms"]["available"]
    assert not scores["tangent_projector"]["available"]
    assert "integration refinement" in scores["tangent_projector"]["reason"]


def test_mmls_tangent_requires_finite_difference_agreement(monkeypatch):
    from types import SimpleNamespace

    from ot_latent_model import evaluation

    class OscillatingProjector:
        def project(self, point):
            return SimpleNamespace(
                point=np.array([point[0], 1e-5 * np.sin(np.pi * point[0] / 1e-5), 0.0]), converged=True
            )

    frame = np.eye(3)[:, [2, 0, 1]]
    chart = Chart(frame[:, 0], frame[:, 1:2], span=np.eye(3), offset=np.zeros(3), projector=OscillatingProjector())
    monkeypatch.setattr(evaluation, "sphere_metric", lambda *args: (0.2, {}))
    rows, _ = evaluation.evaluate(chart, dict(kind="sphere", frame=frame), frame[:, 0], {}, DEFAULTS)
    scores = {row["metric"]: row for row in rows}
    assert scores["normalized_set_rms"]["available"]
    assert not scores["tangent_projector"]["available"]
    assert "finite-difference refinement" in scores["tangent_projector"]["reason"]


def test_rk4_map_jvp_inverse_match_matrix_exponential():
    matrix = np.array([[0.2, 0.1], [-0.05, -0.3]])
    flow = Flow(LinearField(matrix), dict(architecture="mlp", dimension=2, hidden_dim=4), steps=16)
    points = np.array([[0.2, 0.7], [-0.1, 0.3]])
    np.testing.assert_allclose(flow.forward(points), points @ expm(matrix).T, atol=1e-10)
    push = flow.jvp(points, np.broadcast_to(np.eye(2), (2, 2, 2)))
    np.testing.assert_allclose(push, np.broadcast_to(expm(matrix), (2, 2, 2)), atol=1e-9)
    np.testing.assert_allclose(flow.inverse(flow.forward(points)), points, atol=1e-8)


@pytest.mark.parametrize(
    "is_mmls,override,expected",
    [
        (True, None, 16),
        (True, "missing", 16),
        (True, 128, 128),
        (False, 128, 16),
    ],
)
def test_image_projection_budget_can_increase_mmls_without_increasing_flow_work(
    monkeypatch, is_mmls, override, expected
):
    from ot_latent_model import evaluation

    chart = Chart(
        np.zeros(2),
        np.array([[1.0], [0.0]]),
        projector=object() if is_mmls else None,
        flow=None if is_mmls else object(),
    )
    settings = dict(evaluation=dict(projection_starts=16, projection_updates=400, refine_flow=False))
    if override != "missing":
        settings["evaluation"]["mmls_projection_starts"] = override
    targets = np.array([[0.1, 0.2], [-0.2, 0.3]])
    truth = dict(
        kind="image", targets=targets, pixel_scale=1.0, target_ids=np.array([2, 3]), support_ids=np.array([0, 1])
    )
    called = []

    def projection(current, values, **controls):
        called.append(controls["starts"])
        return values.copy(), np.ones(len(values), dtype=bool), np.zeros((len(values), 1))

    monkeypatch.setattr(evaluation, "project", projection)
    scores, arrays = evaluation.evaluate(chart, truth, np.zeros(2), {}, settings)
    assert called == [expected]
    assert scores[0]["available"] and scores[0]["value"] == 0.0
    np.testing.assert_array_equal(arrays["predictions"], targets)


def test_joint_chart_points_and_jacobians_match_linear_flow_solution():
    from ot_latent_model.evaluation import _flow_points_and_jacobians

    matrix = np.array([[0.2, 0.1, 0, 0], [-0.05, -0.3, 0.1, 0], [0, 0, 0.1, 0.05], [0.03, 0, 0, -0.1]])
    mean = np.array([0.1, -0.2, 0.3, 0.4])
    flow = Flow(
        LinearField(matrix), dict(architecture="mlp", dimension=4, hidden_dim=4), mean=mean, steps=32, batch_size=2
    )
    random = np.random.default_rng(19)
    chart = Chart(random.normal(size=4), random.normal(size=(4, 2)), flow=flow)
    u = random.normal(size=(5, 2))
    points, jacobians = _flow_points_and_jacobians(chart, u)
    exact = expm(matrix)
    assert points.shape == (5, 4) and jacobians.shape == (5, 4, 2)
    np.testing.assert_allclose(points, (chart.center + u @ chart.loading.T) @ exact.T + mean, atol=1e-10)
    np.testing.assert_allclose(jacobians, np.broadcast_to(exact @ chart.loading, (5, 4, 2)), atol=1e-10)


@pytest.mark.parametrize("learn_scale", [False, True])
def test_joint_pixel_chart_jacobians_match_finite_differences(learn_scale):
    from ot_latent_model.evaluation import _flow_points_and_jacobians

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = PixelVelocity(9, 0.7, 3, learn_scale).double()
        for parameter in model.parameters():
            parameter.data.add_(torch.randn_like(parameter) * 0.015)
    random = np.random.default_rng(31)
    flow = Flow(
        model, dict(architecture="pixel", dimension=9, hidden_dim=3), mean=random.normal(size=9), steps=4, batch_size=2
    )
    assert flow.pixel_factors is not None
    chart = Chart(random.normal(size=9), random.normal(size=(9, 2)), flow=flow)
    u = random.normal(size=(5, 2)) * 0.1
    points, jacobians = _flow_points_and_jacobians(chart, u)
    np.testing.assert_array_equal(points, chart.points(u))
    for column in range(2):
        delta = np.eye(2)[column] * 1e-5
        numerical = (chart.points(u + delta) - chart.points(u - delta)) / (2e-5)
        np.testing.assert_allclose(jacobians[:, :, column], numerical, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("kind", ["mlp", "mnist", "pixel"])
def test_network_directional_derivatives(kind):
    torch.manual_seed(7)
    if kind == "mlp":
        model = VelocityField(3, 6)
    elif kind == "mnist":
        model = ImageVelocity(784, 784, 64)
    else:
        model = PixelVelocity(7, 0.3, 9, True)
    model = model.double()
    for parameter in model.parameters():
        parameter.data.add_(torch.randn_like(parameter) * 0.003)
    d = model.dimension if hasattr(model, "dimension") else len(model.std)
    x = torch.randn(2, d, dtype=torch.float64)
    v = torch.randn(2, d, 2, dtype=torch.float64)
    value, push = model.value_jvp(x, 0.3, v)
    np.testing.assert_allclose(value.detach(), model(x, 0.3).detach(), atol=1e-12)
    for column in range(2):
        numerical = (model(x + 1e-5 * v[:, :, column], 0.3) - model(x - 1e-5 * v[:, :, column], 0.3)) / (2e-5)
        np.testing.assert_allclose(push[:, :, column].detach(), numerical.detach(), rtol=1e-5, atol=1e-8)


def test_checkpoint_serialization_preserves_frozen_map(tmp_path):
    flow = identity_flow()
    flow.save(tmp_path / "map.pt")
    loaded = load_flow(tmp_path / "map.pt")
    points = np.random.default_rng(1).normal(size=(4, 2))
    np.testing.assert_array_equal(loaded.forward(points), flow.forward(points))


def test_exact_small_jacobian_frame():
    flow = identity_flow(3)
    geometry = flow.frame(np.zeros(3), 2)
    np.testing.assert_allclose(geometry["right"].T @ geometry["right"], np.eye(2), atol=1e-12)
    np.testing.assert_allclose(
        flow.jvp(geometry["center"], geometry["right"]), geometry["left"] * geometry["singular"], atol=1e-12
    )


def test_fixed_ridge_predicts_known_affine_response():
    x = np.random.default_rng(3).normal(size=(300, 2))
    coefficients = np.array([[0.3, -0.2], [0.1, 0.7]])
    target = x @ coefficients
    prediction, _, _ = fixed_ridge(x, target, np.array([0.4, -0.1]), 1e-8)
    np.testing.assert_allclose(prediction, np.array([0.4, -0.1]) @ coefficients, atol=1e-6)


def test_known_zero_noise_is_legal_and_residual_calibration_uses_d_minus_m():
    points = np.array([[-1.0, -0.1], [0, 0.0], [1, 0.1], [0.4, -0.1]])
    sigma, tau, _ = noise_scales(points, 1, dict(DEFAULTS["fsm"], normal_multiplier=0.1))
    variance = np.linalg.svd(points - points.mean(0), compute_uv=False) ** 2 / 3
    assert sigma == pytest.approx(0.1 * np.sqrt(variance[1]))
    assert tau == 0
    assert noise_scales(points, 1, dict(DEFAULTS["fsm"], known_noise_sd=0.0))[0] == 0


def fit_settings():
    return dict(
        DEFAULTS["fsm"],
        seed=42,
        updates=4,
        datasets=16,
        width=0.15,
        ridge=0.001,
        summary="full",
        normal_multiplier=1.0,
        learning_rate=0.05,
        final_learning_rate=0.002,
        save_updates=[0, 1, 2, 3, 4],
        checkpoint_every=1,
    )


def test_single_fsm_loop_and_atomic_interrupted_resume(tmp_path, monkeypatch):
    import ot_latent_model.fsm as module

    flow = identity_flow()
    points = np.random.default_rng(8).normal(size=(12, 2)) * [0.25, 0.02]
    geometry = flow.frame(np.zeros(2), 2)
    settings = fit_settings()
    direct, info = fit_fsm(points, np.zeros(2), flow, geometry, 1, settings)
    original = module.fixed_ridge
    counter = 0

    def interrupted(*args, **kwargs):
        nonlocal counter
        counter += 1
        if counter == 3:
            raise KeyboardInterrupt()
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "fixed_ridge", interrupted)
    with pytest.raises(KeyboardInterrupt):
        fit_fsm(points, np.zeros(2), flow, geometry, 1, settings, checkpoint=tmp_path / "optimizer.npz")
    monkeypatch.setattr(module, "fixed_ridge", original)
    resumed, saved = fit_fsm(points, np.zeros(2), flow, geometry, 1, settings, checkpoint=tmp_path / "optimizer.npz")
    np.testing.assert_array_equal(resumed.loading, direct.loading)
    assert len(saved["trace"]) == 4
    np.testing.assert_array_equal(saved["trajectory"][0], info["initial_loading"])
    np.testing.assert_array_equal(saved["trajectory"][4], direct.loading)


@pytest.mark.parametrize("method", ["local_pca", "pullback_pca", "jacobian_svd", "mmls"])
def test_baselines_recover_an_affine_line(method):
    flow = identity_flow()
    query = np.zeros(2)
    observations = np.c_[np.linspace(-0.4, 0.4, 10), np.zeros(10)]
    chart = fit_baseline(
        method, observations, query, flow, flow.frame(query, 2), 1, dict(DEFAULTS["baselines"], mmls_degree=1)
    )
    np.testing.assert_allclose(chart.points(np.array([[-0.2], [0.3]]))[:, 1], 0, atol=1e-10)
    np.testing.assert_allclose(chart.anchor, query, atol=1e-10)


class LineTruth:
    def points(self, t):
        return np.c_[np.asarray(t), np.zeros(len(t))]

    def derivatives(self, t):
        return np.tile([1.0, 0.0], (len(t), 1))


def test_curve_metric_and_nearest_segments_have_known_zero_solution():
    chart = Chart(np.zeros(2), np.array([[1.0], [0.0]]))
    value, _ = curve_metric(
        chart,
        LineTruth(),
        np.zeros(2),
        0.2,
        dict(DEFAULTS["evaluation"], curve_resolutions=[8, 16, 32]),
        truth_interval=(-1, 1),
    )
    assert value < 1e-7
    np.testing.assert_allclose(
        segment_distances(np.array([[0.5, 1.0], [-1.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 0.0]])), [1.0, 1.0]
    )


def test_curve_metric_rejects_a_domain_without_scoring_ball_exit():
    chart = Chart(np.zeros(2), np.array([[1.0], [0.0]]))
    with pytest.raises(ValueError, match="exit"):
        curve_metric(chart, LineTruth(), np.zeros(2), 1.0, DEFAULTS["evaluation"], truth_interval=(-0.1, 0.1))


@pytest.mark.parametrize("problem", ["excursion", "endpoint", "nonfinite"])
def test_curve_metric_rejects_invalid_mesh_even_with_proposed_exit(monkeypatch, problem):
    from types import SimpleNamespace

    from ot_latent_model import evaluation

    monkeypatch.setattr(evaluation, "first_exit", lambda *args, **kwargs: [-1.0, 1.0])

    def points(coordinates):
        t = np.asarray(coordinates).ravel()
        result = np.c_[t, np.zeros(len(t))]
        if problem == "excursion":
            result[:, 1] = 2 * np.sin(np.pi * t)
        elif problem == "endpoint":
            result *= 0.8
        else:
            result[len(t) // 2, 1] = np.nan
        return result

    chart = SimpleNamespace(points=points, jacobians=lambda u: np.tile([[[1.0], [0.0]]], (len(u), 1, 1)))
    with pytest.raises(ValueError, match="Curve scoring"):
        curve_metric(chart, LineTruth(), np.zeros(2), 1.0, DEFAULTS["evaluation"])


def test_curve_domain_check_allows_small_boundary_roundoff(monkeypatch):
    from ot_latent_model import evaluation

    monkeypatch.setattr(evaluation, "first_exit", lambda *args, **kwargs: [-1.0, 1.0])
    chart = Chart(np.zeros(2), np.array([[1.0 + 1e-6], [0.0]]))
    value, _ = curve_metric(chart, LineTruth(), np.zeros(2), 1.0, DEFAULTS["evaluation"])
    assert value < 1e-5


def test_smoothed_likelihood_matches_analytical_gaussian():
    chart = Chart(np.zeros(2), np.array([[0.7], [0.0]]))
    observations = np.random.default_rng(5).normal(size=(8, 2)) * 0.3
    value, _ = likelihood(
        chart,
        observations,
        0.2,
        0.0,
        dict(DEFAULTS["evaluation"], smoothing=0.5, likelihood_partitions=[8, 9], likelihood_tolerance=1e-8),
    )
    expected = -multivariate_normal.logpdf(
        observations, mean=np.zeros(2), cov=np.diag([0.7**2 + 0.5**2, 0.2**2 + 0.5**2])
    ).mean()
    assert value == pytest.approx(expected, abs=1e-8)


def test_surface_volume_metric_matches_known_tangent_plane_score():
    """A 2-sphere cap has uniform cos(theta); its tangent disk has density 2r/R²."""
    frame = np.eye(6)
    chart = Chart(frame[:, 0], frame[:, 1:3])
    radius = 0.32
    value, _ = sphere_metric(
        chart,
        frame,
        radius,
        dict(
            DEFAULTS["evaluation"],
            surface_levels=[2, 3, 4, 5, 6],
            relative_tolerance=1e-4,
            absolute_tolerance=1e-8,
            projection_starts=2,
        ),
    )
    forward_squared = radius**4 / 12
    reverse_squared = (2 * radius**2 + radius**4 / 2 - 4 / 3 * ((1 + radius**2) ** 1.5 - 1)) / radius**2
    expected = np.sqrt((forward_squared + reverse_squared) / 2) / radius
    assert value == pytest.approx(expected, rel=1e-4, abs=1e-7)


def parabola_chart():
    class ParabolaField(torch.nn.Module):
        def forward(self, x, t):
            return torch.stack([torch.zeros_like(x[:, 0]), 0.5 * x[:, 0] ** 2], 1)

        def value_jvp(self, x, t, vectors=None):
            tangent = None
            if vectors is not None:
                tangent = torch.stack([torch.zeros_like(vectors[:, 0]), x[:, 0, None] * vectors[:, 0]], 1)
            return self.forward(x, t), tangent

    flow = Flow(ParabolaField(), dict(architecture="mlp", dimension=2, hidden_dim=4), steps=2)
    return Chart(np.zeros(2), np.array([[1.0], [0.0]]), flow=flow)


def test_batched_projection_matches_parabola_minimum_and_ball_boundary():
    from ot_latent_model.evaluation import project

    chart = parabola_chart()
    targets = np.array([[0.5, 0.3], [-0.4, 0.15], [0.0, 0.0]])
    prediction, converged = project(chart, targets, iterations=100)
    for target, point in zip(targets, prediction):
        roots = np.roots([0.5, 0, 1 - target[1], -target[0]])
        candidates = np.array([[r.real, 0.5 * r.real**2] for r in roots if abs(r.imag) < 1e-10])
        expected = candidates[np.argmin(np.sum((candidates - target) ** 2, axis=1))]
        np.testing.assert_allclose(point, expected, atol=1e-5)
    bounded, _ = project(chart, targets[:1], query=np.zeros(2), radius=0.2, iterations=100)
    assert np.linalg.norm(bounded[0]) == pytest.approx(0.2, abs=1e-6)
    assert bounded[0, 1] == pytest.approx(0.5 * bounded[0, 0] ** 2, abs=1e-9)


def test_projected_noise_has_the_declared_normal_and_tangent_covariance():
    from ot_latent_model.fsm import projected_noise

    generator = torch.Generator().manual_seed(54)
    n = 40000
    basis = torch.eye(4, dtype=torch.float64)[:, :2].expand(n, -1, -1)
    normal = torch.randn(n, 4, generator=generator, dtype=torch.float64)
    tangent = torch.randn(n, 2, generator=generator, dtype=torch.float64)
    sample = projected_noise(basis, normal, tangent, 0.2, 0.3).numpy()
    np.testing.assert_allclose(np.cov(sample, rowvar=False), np.diag([0.09, 0.09, 0.04, 0.04]), atol=0.002)
    only_normal = projected_noise(basis, normal, None, 0.2, 0.0)
    torch.testing.assert_close(only_normal[:, :2], torch.zeros(n, 2, dtype=torch.float64), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_line_normal_projection_matches_qr_and_rejects_degenerate_tangents(dtype):
    from ot_latent_model.fsm import projected_noise

    generator = torch.Generator().manual_seed(71)
    tangent = torch.randn(128, 32, 1, generator=generator, dtype=dtype)
    draw = torch.randn(128, 32, generator=generator, dtype=dtype)
    basis = torch.linalg.qr(tangent, mode="reduced")[0][..., 0]
    expected = 0.3 * (draw - basis * (basis * draw).sum(1, keepdim=True))
    actual = projected_noise(tangent, draw, None, 0.3, 0.0)
    torch.testing.assert_close(actual, expected)
    tangent[0] = 0
    with pytest.raises(ValueError, match="tangent rank"):
        projected_noise(tangent, draw, None, 0.3, 0.0)


def test_projection_skips_stationary_starts_without_moving_their_solutions(monkeypatch):
    from ot_latent_model.evaluation import project

    calls = []
    original = Chart.points

    def counted(chart, coordinates):
        calls.append(len(coordinates))
        return original(chart, coordinates)

    monkeypatch.setattr(Chart, "points", counted)
    points, converged = project(parabola_chart(), np.array([[0.0, 0.0], [0.9, 0.1]]), starts=2)
    np.testing.assert_array_equal(points[0], [0.0, 0.0])
    assert converged.all()
    assert 2 in calls
    assert calls.count(4) == 2  # Initial derivatives and final point selection.


def test_backtracking_stops_after_a_feasible_full_step(monkeypatch):
    from ot_latent_model.evaluation import project

    calls = []
    original = Chart.points

    def counted(chart, coordinates):
        calls.append(len(coordinates))
        return original(chart, coordinates)

    monkeypatch.setattr(Chart, "points", counted)
    target = np.array([[0.9, 0.1]])
    prediction, _ = project(parabola_chart(), target, starts=2, iterations=1)
    assert np.sum((prediction - target) ** 2) < 0.1
    # Origin, current bank, one accepted trial bank, and final selection.
    assert calls == [1, 2, 2, 2]


def test_explicit_flow_refinement_audits_the_same_base_score():
    from ot_latent_model.evaluation import evaluate

    chart = Chart(np.zeros(2), np.array([[1.0], [0.0]]), flow=identity_flow())
    targets = np.array([[0.2, 0.1], [-0.4, 0.2]])
    truth = dict(
        kind="image", targets=targets, pixel_scale=1.0, target_ids=np.array([2, 3]), support_ids=np.array([0, 1])
    )
    settings = dict(evaluation=dict(DEFAULTS["evaluation"], refine_flow=False))
    base, arrays = evaluate(chart, truth, np.zeros(2), {}, settings)
    settings["evaluation"]["refine_flow"] = True
    checked, checked_arrays = evaluate(chart, truth, np.zeros(2), {}, settings)
    assert base[0]["available"] and checked[0]["available"]
    assert checked[0]["value"] == pytest.approx(base[0]["value"])
    assert "integration_change" not in base[0]["diagnostics"]
    assert checked[0]["diagnostics"]["integration_change"] == pytest.approx(0.0)
    np.testing.assert_allclose(arrays["predictions"], checked_arrays["predictions"])


def test_matrix_free_frame_recovers_a_separated_leading_subspace():
    rates = np.r_[1.0, 0.5, 0.0, np.full(62, -3.0)]
    flow = Flow(LinearField(np.diag(rates)), dict(architecture="mlp", dimension=65, hidden_dim=4), steps=8)
    frame = flow.frame(np.zeros(65), 3, seed=8, dense_limit=32)
    np.testing.assert_allclose(frame["singular"], np.exp(rates[:3]), rtol=0.001)
    np.testing.assert_allclose(frame["right"].T @ frame["right"], np.eye(3), atol=1e-10)


def test_mmls_nonlinear_chart_passes_exactly_through_query():
    from ot_latent_model.baselines import fit_baseline

    coordinate = np.linspace(-0.5, 0.5, 41)
    observations = np.c_[coordinate, 0.3 * coordinate**2]
    query = np.array([0.1, 0.003])
    chart = fit_baseline(
        "mmls", observations, query, None, None, 1, dict(DEFAULTS["baselines"], mmls_degree=2, mmls_bandwidth=2.0)
    )
    assert chart.projector is not None
    np.testing.assert_allclose(chart.anchor, query, atol=1e-13)


def test_one_invalid_projection_start_cannot_erase_valid_solutions():
    from ot_latent_model.evaluation import project

    class BoundedParabola:
        dimension = 1
        projector = True

        def points(self, u):
            if np.any(abs(u) > 0.6):
                raise ValueError("Outside the chart domain")
            return np.c_[u[:, 0], u[:, 0] ** 2]

        def jacobians(self, u):
            return np.stack([np.ones_like(u), 2 * u], axis=1)

    targets = np.array([[0.2, 0.04], [0.4, 0.16]])
    prediction, converged = project(BoundedParabola(), targets, starts=20)
    np.testing.assert_allclose(prediction, targets, atol=1e-8)
    assert converged.all()


def test_failed_projection_retains_better_feasible_iterates(monkeypatch):
    from ot_latent_model import evaluation

    def interrupted_solver(residual, initial, **kwargs):
        residual(np.array([0.4]))
        raise ValueError("A later coordinate is invalid")

    monkeypatch.setattr(evaluation, "least_squares", interrupted_solver)
    chart = Chart(np.zeros(2), np.array([[1.0], [0.0]]))
    prediction, converged, coordinates = evaluation._project_scipy(
        chart,
        np.array([[0.5, 0.2]]),
        initial_coordinates=np.zeros((1, 1, 1)),
        return_coordinates=True,
    )
    np.testing.assert_array_equal(prediction, [[0.4, 0.0]])
    np.testing.assert_array_equal(coordinates, [[0.4]])
    assert not converged.any()

    from types import SimpleNamespace

    def converged_solver(residual, initial, **kwargs):
        residual(np.array([0.4 + 1e-12]))
        return SimpleNamespace(x=np.array([0.4]), success=True)

    monkeypatch.setattr(evaluation, "least_squares", converged_solver)
    prediction, converged = evaluation._project_scipy(
        chart,
        np.array([[0.5, 0.2]]),
        initial_coordinates=np.zeros((1, 1, 1)),
    )
    np.testing.assert_array_equal(prediction, [[0.4, 0.0]])
    assert converged.all()


@pytest.mark.parametrize(
    "task", ["circle_r3", "wavy_ring_r2", "sphere_great_circle", "torus_coordinate", "torus_mixed_12"]
)
def test_synthetic_truth_derivatives_match_finite_differences(task):
    from ot_latent_model.datasets import Curve

    curve = Curve(task)
    parameters = np.array([-0.1, 0.0, 0.17])
    step = 1e-6
    numerical = (curve.points(parameters + step) - curve.points(parameters - step)) / (2 * step)
    np.testing.assert_allclose(curve.derivatives(parameters), numerical, atol=1e-9, rtol=1e-7)


def test_mnist_renderer_angle_and_log_scale_derivatives():
    from ot_latent_model.datasets import SplineRenderer

    row, column = np.mgrid[:28, :28]
    image = np.exp(-((row - 9) ** 2 / 20 + (column - 18) ** 2 / 35))
    image += 0.2 * np.exp(-((row - 2) ** 2 + (column - 3) ** 2) / 6)
    renderer = SplineRenderer(image / image.max())
    angles = np.array([-17.3, 4.2, 23.7])
    widths = np.array([-0.08, 0.03, 0.11])
    values, derivatives = renderer.render(angles, widths, derivatives=True)
    assert values.shape == (3, 784) and derivatives.shape == (3, 784, 2)
    for axis, step in [(0, 1e-4), (1, 1e-6)]:
        plus = renderer.render(angles + (step if axis == 0 else 0), widths + (step if axis == 1 else 0))
        minus = renderer.render(angles - (step if axis == 0 else 0), widths - (step if axis == 1 else 0))
        np.testing.assert_allclose(derivatives[:, :, axis], (plus - minus) / (2 * step), atol=2e-8, rtol=2e-5)


def test_sphere_cap_sampler_matches_the_known_two_sphere_cdf():
    from ot_latent_model.datasets import cap_points, sphere_frame

    quantiles = np.linspace(0.0, 1.0, 501)
    frame = sphere_frame()
    points = cap_points(frame, 2, 0.4, quantiles, np.ones((len(quantiles), 5)))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1.0, atol=1e-13)
    cosine = points @ frame[:, 0]
    np.testing.assert_allclose(cosine, 1 - quantiles * 0.4**2 / 2, atol=1e-9)


def test_dense_frame_resolves_the_full_retained_image_subspace():
    rates = np.r_[3.0, np.linspace(0.5, -0.5, 64)]
    flow = Flow(
        LinearField(np.diag(rates)), dict(architecture="mlp", dimension=65, hidden_dim=4), dtype="float32", steps=16
    )
    geometry = flow.frame(np.zeros(65), 16)
    expected = np.eye(65)[:, :16]
    error = geometry["right"] - expected @ (expected.T @ geometry["right"])
    assert np.linalg.norm(error) < 1e-10
    assert geometry["svd_relative_residual"] < 1e-10


def test_endpoint_and_jvp_are_independent_of_point_batching():
    torch.manual_seed(11)
    flow = Flow(VelocityField(3, 8), dict(architecture="mlp", dimension=3, hidden_dim=8), steps=4, batch_size=1)
    random = np.random.default_rng(12)
    points = flow.tensor(random.normal(size=(23, 3)))
    vectors = flow.tensor(random.normal(size=(23, 3, 2)))
    with torch.no_grad():
        a, da = flow.push(points, vectors)
        flow.batch_size = 16
        b, db = flow.push(points, vectors)
    np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-12)
    np.testing.assert_allclose(da.numpy(), db.numpy(), atol=1e-12)


@pytest.mark.parametrize("dimension", [1, 3, 4, 5])
def test_surface_measure_matches_cap_and_disk_integrals_in_each_dimension(dimension):
    """Independent radial/angle integrals qualify the entire dimension sweep."""
    from scipy.integrate import quad

    from ot_latent_model.evaluation import directions

    radius = 0.32
    angle = 2 * np.arcsin(radius / 2)
    frame = np.eye(6)
    chart = Chart(frame[:, 0], frame[:, 1 : dimension + 1])
    value, _ = sphere_metric(
        chart,
        frame,
        radius,
        dict(
            DEFAULTS["evaluation"],
            surface_levels=[2, 3, 4, 5, 6],
            relative_tolerance=1e-4,
            absolute_tolerance=1e-7,
            surface_max_nodes=4096,
        ),
    )
    cap_mass = quad(lambda t: np.sin(t) ** (dimension - 1), 0, angle)[0]
    forward = (
        quad(
            lambda t: (1 - np.cos(t)) ** 2 * np.sin(t) ** (dimension - 1),
            0,
            angle,
        )[0]
        / cap_mass
    )
    reverse = quad(
        lambda r: (np.sqrt(1 + r * r) - 1) ** 2 * r ** (dimension - 1),
        0,
        radius,
    )[0] / (radius**dimension / dimension)
    assert value == pytest.approx(np.sqrt((forward + reverse) / 2) / radius, rel=2e-5)

    omega, weights = directions(dimension, 4)
    assert (weights > 0).all()
    assert weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(omega.T @ (weights[:, None] * omega), np.eye(dimension) / dimension, atol=1e-14)
    np.testing.assert_allclose((weights[:, None] * omega**4).sum(0), 3 / (dimension * (dimension + 2)), atol=1e-14)


@pytest.mark.parametrize("scale", [1e-3, 3.0])
@pytest.mark.parametrize("radius", [None, 0.25])
def test_projection_coordinates_survive_whitening_and_continue_the_same_chart(scale, radius):
    from ot_latent_model.evaluation import project

    chart = Chart(np.array([0.1, -0.2]), scale * np.array([[2.0], [1.0]]), flow=identity_flow(2))
    targets = np.array([[0.7, 0.4], [-0.5, 0.1]])
    points, converged, coordinates = project(
        chart,
        targets,
        query=chart.center,
        radius=radius,
        return_coordinates=True,
    )
    expected = (targets - chart.center) @ chart.loading / np.sum(chart.loading**2)
    if radius is not None:
        length = np.linalg.norm(expected @ chart.loading.T, axis=1)
        expected *= np.minimum(1.0, radius / np.maximum(length, 1e-30))[:, None]
    np.testing.assert_allclose(coordinates, expected, atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(chart.points(coordinates), points, atol=1e-10)
    continued, _, continued_coordinates = project(
        chart,
        targets,
        query=chart.center,
        radius=radius,
        initial_coordinates=coordinates,
        return_coordinates=True,
    )
    np.testing.assert_allclose(continued, points, atol=1e-8)
    np.testing.assert_allclose(chart.points(continued_coordinates), continued, atol=1e-10)


def test_constrained_refinement_cannot_erase_a_better_feasible_candidate(monkeypatch):
    import ot_latent_model.evaluation as evaluation

    chart = parabola_chart()
    targets = np.array([[0.5, 0.3]])
    called = []

    def worse_refinement(current, values, **kwargs):
        assert kwargs["initial_coordinates"].shape == (len(values), 1, current.dimension)
        called.append(True)
        return np.zeros_like(values), np.ones(len(values), bool), np.zeros((len(values), 1))

    monkeypatch.setattr(evaluation, "_project_scipy", worse_refinement)
    points, converged, coordinates = evaluation.project(
        chart,
        targets,
        query=np.zeros(2),
        radius=1.0,
        starts=2,
        iterations=1,
        return_coordinates=True,
    )
    assert called
    assert np.sum((points - targets) ** 2) < 0.05
    assert not converged[0]
    np.testing.assert_allclose(chart.points(coordinates), points, atol=1e-12)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("learn_scale", [False, True])
def test_exact_pixel_reduction_matches_full_rk4_endpoint_and_jvp(dtype, reverse, learn_scale):
    from ot_latent_model.flows import Flow, PixelVelocity, integrate

    generator = torch.Generator().manual_seed(719)
    model = PixelVelocity(17, 0.4, 4, learn_scale=learn_scale)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.15, generator=generator)
        if learn_scale:
            model.log_affine_scale.fill_(np.log(0.4))
    flow = Flow(model, dict(dimension=17, grid="cosine"), dtype=dtype, steps=12)
    assert flow.pixel_factors is not None
    points = torch.randn(6, 17, generator=generator, dtype=flow.dtype)
    vectors = torch.randn(6, 17, 3, generator=generator, dtype=flow.dtype)
    grid = flow.grid[::-1] if reverse else flow.grid
    with torch.no_grad():
        expected, expected_jvp = integrate(flow.model, points, grid, vectors)
        actual, actual_jvp = flow.push(points, vectors, reverse=reverse)
        plain, _ = integrate(flow.model, points, grid)
        actual_plain, _ = flow.push(points, reverse=reverse)
    tolerance = 5e-12 if dtype == "float64" else 2e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_jvp, expected_jvp, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_plain, plain, atol=tolerance, rtol=tolerance)


def test_reduced_pixel_reverse_mode_and_dense_query_frame_match_full_field():
    from ot_latent_model.flows import Flow, PixelVelocity, integrate

    generator = torch.Generator().manual_seed(823)
    model = PixelVelocity(17, 0.6, 4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.1, generator=generator)
    flow = Flow(model, dict(dimension=17), dtype="float64", steps=12)
    point = torch.randn(1, 17, generator=generator, dtype=flow.dtype)
    direction = torch.randn(1, 17, 1, generator=generator, dtype=flow.dtype)
    cotangent = torch.randn(1, 17, generator=generator, dtype=flow.dtype)
    _, vjp = torch.func.vjp(flow.forward_torch, point)
    _, tangent = flow.push(point, direction)
    torch.testing.assert_close(
        (vjp(cotangent)[0] * direction[:, :, 0]).sum(), (cotangent * tangent[:, :, 0]).sum(), atol=2e-11, rtol=2e-11
    )
    query = flow.forward(np.zeros(17))
    frame = flow.frame(query, 17)
    with torch.no_grad():
        _, reference = integrate(
            flow.model, flow.tensor(frame["center"][None]), flow.grid, flow.tensor(np.eye(17)[None])
        )
    np.testing.assert_allclose(
        frame["left"] * frame["singular"] @ frame["right"].T, reference[0].numpy(), atol=2e-11, rtol=2e-11
    )


def test_pixel_reduction_does_not_approximate_nonuniform_affine_scales():
    from ot_latent_model.flows import Flow, PixelVelocity, integrate

    model = PixelVelocity(17, 0.6, 4)
    model.std[0] = 0.8
    flow = Flow(model, dict(dimension=17), dtype="float64", steps=12)
    assert flow.pixel_factors is None
    points = flow.tensor(np.random.default_rng(54).normal(size=(3, 17)))
    expected, _ = integrate(flow.model, points, flow.grid)
    actual, _ = flow.push(points)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_float32_pixel_flow_inverts_known_targets_in_float64_geometry():
    from ot_latent_model.flows import Flow, PixelVelocity

    generator = torch.Generator().manual_seed(924)
    model = PixelVelocity(17, 0.6, 4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.15, generator=generator)
    flow = Flow(model, dict(dimension=17), dtype="float32", steps=12)
    precise = flow.refined(factor=1)
    known = np.random.default_rng(231).normal(0, 0.3, (3, 17))
    targets = precise.forward(known)
    inverse = flow.inverse(targets)
    np.testing.assert_allclose(precise.forward(inverse), targets, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(inverse, known, atol=2e-8, rtol=2e-8)


def test_pixel_projection_keeps_an_exact_known_chart_point_in_float64():
    from ot_latent_model.evaluation import project
    from ot_latent_model.flows import Flow, PixelVelocity
    from ot_latent_model.geometry import Chart

    generator = torch.Generator().manual_seed(762)
    model = PixelVelocity(17, 0.6, 4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.15, generator=generator)
    flow = Flow(model, dict(dimension=17), dtype="float32", steps=12)
    loading = np.random.default_rng(872).normal(size=(17, 1))
    chart = Chart(np.zeros(17), loading, flow=flow)
    target = flow.refined(factor=1).forward(np.zeros((1, 17)))
    prediction, converged = project(chart, target, starts=2, iterations=40)
    np.testing.assert_allclose(prediction, target, atol=1e-11, rtol=1e-11)
    assert converged.all()


def test_scipy_projection_starts_respect_physical_chart_scale(monkeypatch):
    from types import SimpleNamespace

    from ot_latent_model import evaluation

    starts = []

    def inspect(residual, initial, **kwargs):
        starts.append(initial.copy())
        return SimpleNamespace(x=initial, success=True)

    monkeypatch.setattr(evaluation, "least_squares", inspect)
    banks = []
    for scale in [1.0, 0.01]:
        starts.clear()
        chart = Chart(np.zeros(2), np.array([[scale], [0.0]]))
        evaluation._project_scipy(chart, np.array([[50.0, 3.0]]), starts=5, seed=7)
        banks.append(np.asarray(starts) * scale)
    assert banks[0].shape == (5, 1)
    np.testing.assert_allclose(banks[0], banks[1], rtol=1e-13, atol=1e-13)
