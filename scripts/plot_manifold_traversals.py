import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_synthetic import METHODS, PDF_METADATA, REPO

SHAPES = {"mnist": (28, 28), "frey_faces": (28, 20), "head_turning": (32, 32), "coil20": (128, 128)}
STEPS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
NOISE_LEVELS = [0, 0.0025, 0.005, 0.01, 0.02, 0.04]
FLOW_SETUPS = [
    ("rotation", "MNIST: rotation flow"),
    ("rotation_width", "MNIST: rotation + scale flow"),
    ("identities10_rotation", "MNIST: ten-template flow"),
]


def examples():
    mnist = dict(repeat=0, count=20, dimension=1, radius=20)
    faces = dict(repeat=0, count=20, dimension=2, radius=1.0)
    plan = [
        dict(
            name="mnist_rotation",
            study="mnist_rotation",
            where=dict(mnist, query_id="45293:rotation"),
            dataset="mnist",
            title="MNIST rotation",
            axes=1,
        ),
        dict(
            name="frey_faces",
            study="frey_faces",
            where=dict(faces, query_id="177", family="count_dimension"),
            dataset="frey_faces",
            title="Frey Faces",
            axes=2,
        ),
        dict(
            name="head_turning",
            study="head_turning",
            where=dict(faces, query_id="590"),
            dataset="head_turning",
            title="Head turning",
            axes=2,
        ),
        dict(
            name="coil20",
            study="coil20",
            where=dict(repeat=0, count=4, dimension=1, radius=40, query_id="0"),
            dataset="coil20",
            title="COIL-20",
            axes=1,
        ),
    ]
    for setup, title in FLOW_SETUPS:
        where = dict(mnist, query_id="45293:" + setup)
        plan.append(
            dict(name="mnist_flow_" + setup, study="mnist_variants", where=where, dataset="mnist", title=title, axes=1)
        )
    for level in NOISE_LEVELS:
        name = f"mnist_noise_{level:g}".replace(".", "p")
        where = dict(mnist, query_id="45293:rotation", noise_sd=level)
        title = f"MNIST: observation noise SD = {level:g}"
        plan.append(dict(name=name, study="mnist_noise", where=where, dataset="mnist", title=title, axes=1))
    return plan


def sheets(studies=None):
    result = []
    for example in examples():
        if studies and example["study"] not in studies:
            continue
        for axis in range(example["axes"]):
            name = example["name"] + (f"_pc{axis + 1}" if example["axes"] > 1 else "")
            result.append(dict(example, name=name, axis=axis + 1))
    return result


def find_case(example):
    from ot_latent_model.datasets import cases
    from ot_latent_model.workflow import load_settings

    settings = load_settings("images/" + example["study"])
    selected = [c for c in cases(settings) if all(c.get(k) == v for k, v in example["where"].items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one fixed example: {example['name']}")
    return settings, selected[0]


def reference_directions(observations, query, dimension):
    _, singular, vt = np.linalg.svd(observations - observations.mean(0), full_matrices=False)
    if singular[dimension - 1] <= singular[0] * 1e-12:
        raise ValueError("Reference observations do not span the requested directions")
    directions = vt[:dimension].copy()
    for direction in directions:
        if direction[np.argmax(abs(direction))] < 0:
            direction *= -1
    scales = np.sqrt(np.mean(((observations - query) @ directions.T) ** 2, axis=0))
    return directions, scales


def render_example(example, runs, arrays, device, reference):
    from ot_latent_model.datasets import model_path
    from ot_latent_model.flows import load_flow
    from ot_latent_model.io import read_json
    from ot_latent_model.workflow import load_fit

    settings, case = find_case(example)
    run = runs / example["study"]
    folder = run / "cases" / case["case_id"]
    complete = read_json(folder / "complete.json")
    with np.load(folder / "observations.npz") as saved:
        observations, query = saved["observations"], saved["query"]
    if example["dataset"] == "mnist":
        directions, scales = reference
    else:
        directions, scales = reference_directions(observations, query, example["axes"])
    dtype = settings["model"]["dtype"]
    if dtype == "auto":
        dtype = "float64" if len(query) <= 8 else "float32"
    flow = load_flow(model_path(settings, case), device=device, dtype=dtype, steps=settings["model"]["steps"])
    values = [
        dict(query=query, observations=observations, reference_direction=directions[j], scale=scales[j], steps=STEPS)
        for j in range(example["axes"])
    ]
    for method in METHODS:
        chart = jacobian = None
        fit_id = complete["fits"][method]
        if fit_id is not None:
            chart, _ = load_fit(method, flow, run / "fits" / fit_id)
            try:
                jacobian = chart.jacobians(np.zeros((1, chart.dimension)))[0]
                if not np.isfinite(jacobian).all() or np.linalg.matrix_rank(jacobian) != chart.dimension:
                    jacobian = None
            except (ValueError, np.linalg.LinAlgError):
                jacobian = None
        for j, sheet in enumerate(values):
            images = np.full((len(STEPS), len(query)), np.nan)
            valid = np.zeros(len(STEPS), dtype=bool)
            coordinates = np.full((len(STEPS), case["dimension"]), np.nan)
            if jacobian is not None:
                velocity = np.linalg.lstsq(jacobian, directions[j], rcond=1e-12)[0]
                speed = float(np.linalg.norm(jacobian @ velocity))
                if speed >= 1e-10:
                    velocity /= speed
                    coordinates = STEPS[:, None] * scales[j] * velocity
                    sheet[method + "_velocity"] = velocity
                    sheet[method + "_jacobian"] = jacobian
                    if chart.projector is not None:
                        # MMLS may converge for some coordinates and fail for others.
                        for k, coordinate in enumerate(coordinates):
                            try:
                                image = chart.points(coordinate[None])[0]
                                if np.isfinite(image).all():
                                    images[k], valid[k] = image, True
                            except (ValueError, np.linalg.LinAlgError):
                                pass
                    else:
                        images = chart.points(coordinates)
                        valid = np.isfinite(images).all(axis=1)
                        if not valid.all():
                            raise ValueError("Nonfinite rendered images")
            sheet[method + "_images"] = images
            sheet[method + "_coordinates"] = coordinates
            sheet[method + "_available"] = valid
    for j, sheet in enumerate(values):
        name = example["name"] + (f"_pc{j + 1}" if example["axes"] > 1 else "")
        np.savez_compressed(arrays / (name + ".npz"), **sheet)
    print(f"Rendered {example['name']} ({case['case_id']})", flush=True)


def plot_sheet(sheet, arrays, output):
    shape = SHAPES[sheet["dataset"]]
    aspect = shape[0] / shape[1]
    fig = plt.figure(figsize=(5.5, 1.25 + 4.4 * aspect))
    grid = fig.add_gridspec(6, 5, left=0.235, right=0.985, top=0.94, bottom=0.025, hspace=0.30, wspace=0.07)

    def tile(ax, pixels):
        decoded = pixels if sheet["dataset"] == "coil20" else (pixels + 1) / 2
        ax.imshow(decoded.reshape(shape), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color("#555555")
        ax.spines[:].set_linewidth(0.55)

    with np.load(arrays / (sheet["name"] + ".npz")) as values:
        query_ax = fig.add_subplot(grid[0, 2])
        tile(query_ax, values["query"])
        query_ax.set_title("Original query", fontsize=8, pad=4)
        for i, method in enumerate(METHODS, start=1):
            label = METHODS[method][0]
            for k in range(len(STEPS)):
                ax = fig.add_subplot(grid[i, k])
                if values[method + "_available"][k]:
                    tile(ax, values[method + "_images"][k])
                else:
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_xlim(-0.5, shape[1] - 0.5)
                    ax.set_ylim(shape[0] - 0.5, -0.5)
                    ax.set_aspect("equal")
                    ax.text(
                        0.5,
                        0.5,
                        "Unavailable",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="#666666",
                        transform=ax.transAxes,
                    )
                    ax.spines[:].set_color("#555555")
                    ax.spines[:].set_linewidth(0.55)
                if k == 0:
                    ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=8, color="#222222", fontsize=8)
                if i == 1:
                    ax.set_title([r"$-\ell$", r"$-\ell/2$", "$0$", r"$+\ell/2$", r"$+\ell$"][k], fontsize=8, pad=4)
    title = sheet["title"] + (f" — PC {sheet['axis']} slice" if sheet["axes"] > 1 else "")
    fig.suptitle(title, x=0.61, y=0.992, fontsize=9)
    fig.savefig(output / (sheet["name"] + ".pdf"), metadata={**PDF_METADATA, "Title": title})
    fig.savefig(output / (sheet["name"] + ".png"), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "figures/manifold_traversals")
    parser.add_argument(
        "--arrays",
        type=Path,
        help="Folder of traversal arrays (default: the saved arrays; OUTPUT/arrays with --render)",
    )
    parser.add_argument(
        "--render", type=Path, metavar="RUNS", help="Recompute the arrays from RUNS/<study> run folders"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Device for --render")
    parser.add_argument("--list-cases", action="store_true", help="Print the example case IDs per study and exit")
    names = sorted({example["study"] for example in examples()})
    parser.add_argument("--studies", nargs="+", choices=names, help="Restrict to these studies (default: all six)")
    args = parser.parse_args()
    sys.path.insert(0, str(REPO))
    if args.list_cases:
        needed = {}
        for example in examples():
            needed.setdefault(example["study"], []).append(find_case(example)[1]["case_id"])
        for study, ids in needed.items():
            print(f"images/{study}: {' '.join(ids)}")
        return
    output = args.output.resolve()
    saved = REPO / "figures/manifold_traversals/arrays"
    arrays = (args.arrays or (output / "arrays" if args.render else saved)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.render:
        import torch

        if arrays.exists() and any(arrays.iterdir()):
            parser.error("--render writes new arrays; choose an output folder without existing arrays")
        arrays.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        runs = args.render.resolve()
        primary = examples()[0]
        _, case = find_case(primary)
        with np.load(runs / primary["study"] / "cases" / case["case_id"] / "observations.npz") as data:
            reference = reference_directions(data["observations"], data["query"], 1)
        for example in examples():
            if not args.studies or example["study"] in args.studies:
                render_example(example, runs, arrays, args.device, reference)
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "axes.grid": False,
        }
    )
    selected = sheets(args.studies)
    for sheet in selected:
        plot_sheet(sheet, arrays, output)
    print(f"Wrote {len(selected)} traversal sheets to {output}")


if __name__ == "__main__":
    main()
