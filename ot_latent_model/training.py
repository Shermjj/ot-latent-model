import copy
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .datasets import training_samples
from .flows import Flow, build_model
from .io import digest, file_hash, read_json, rng, write_json


def train(settings, case, output, *, device="cuda", stop_after=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(settings["training"])
    if config["weights"] not in {"raw", "ema"}:
        raise ValueError("Training weights must be raw or ema")
    training = training_samples(settings, case)
    validation = training_samples(settings, case, validation=True)
    training_seed = int(case.get("training_seed", config.get("seed", settings["seed"])))
    dimension = training.shape[1]
    architecture = config["architecture"]
    model_config = dict(
        architecture=architecture,
        dimension=dimension,
        hidden_dim=config["hidden_dim"],
        steps=settings["model"]["steps"],
        grid=settings["model"]["grid"],
        learn_scale=architecture == "pixel",
    )
    mean = training.mean(0) if config["center"] else np.zeros(dimension)
    std = np.maximum(training.std(0, ddof=1), 0.02)
    torch.manual_seed(training_seed)
    model = build_model(model_config).to(device=device, dtype=torch.float32)
    if architecture == "pixel":
        model.std.copy_(torch.as_tensor(std, dtype=torch.float32, device=device))
        if hasattr(model, "log_affine_scale"):
            model.log_affine_scale.data.fill_(float(np.log(np.sqrt(np.mean(std**2)))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    ema = copy.deepcopy(model).eval()
    updates = int(config["updates"])
    batch = int(config["batch_size"])
    identity = digest([config, model_config, training_seed, training, validation])
    if (output / "complete.json").exists():
        complete = read_json(output / "complete.json")
        if complete["identity"] != identity or complete["flow_sha256"] != file_hash(output / "flow.pt"):
            raise ValueError("Completed training identity/artifact changed")
        return output
    progress = output / "training.pt"
    history = []
    first = 0
    if progress.exists():
        state = torch.load(progress, map_location=device, weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Training resume settings/data changed")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        first = state["step"]
        history = state["history"]
    checkpoints = set(config["checkpoints"])
    requested = checkpoints | {updates}
    source = config["coupling"]
    paired = None
    if source == "global":
        random = rng(training_seed, "global_coupling")
        z = random.normal(size=training.shape)
        cost = (z * z).sum(1)[:, None] + ((training - mean) ** 2).sum(1)[None] - 2 * z @ (training - mean).T
        _, assignment = linear_sum_assignment(cost)
        paired = (z, training[assignment] - mean)
    elif source != "minibatch":
        raise ValueError("Coupling must be global or minibatch")
    probes = []
    for probe in range(config["validation_batches"]):
        random = rng(settings["seed"], "validation_probe", probe)
        y = validation[random.integers(len(validation), size=batch)] - mean
        z = random.normal(size=y.shape)
        cost = (z * z).sum(1)[:, None] + (y * y).sum(1)[None] - 2 * z @ y.T
        _, assignment = linear_sum_assignment(cost)
        probes.append(
            (
                torch.tensor(z, device=device, dtype=torch.float32),
                torch.tensor(y[assignment], device=device, dtype=torch.float32),
                torch.tensor(random.uniform(size=(batch, 1)), device=device, dtype=torch.float32),
            )
        )
    for step in range(first, min(updates, stop_after or updates)):
        random = rng(training_seed, "batch", step)
        if paired is None:
            target = training[random.integers(len(training), size=batch)] - mean
            latent = random.normal(size=target.shape)
            cost = (latent * latent).sum(1)[:, None] + (target * target).sum(1)[None] - 2 * latent @ target.T
            _, assignment = linear_sum_assignment(cost)
            target = target[assignment]
        else:
            indices = random.integers(len(training), size=batch)
            latent, target = (array[indices] for array in paired)
        time = torch.tensor(random.uniform(size=(batch, 1)), device=device, dtype=torch.float32)
        z = torch.tensor(latent, device=device, dtype=torch.float32)
        y = torch.tensor(target, device=device, dtype=torch.float32)
        value = (1 - time) * z + time * y
        loss = torch.mean((model(value, time) - (y - z)) ** 2)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite global training loss")
        rate = config["final_learning_rate"] + (config["learning_rate"] - config["final_learning_rate"]) * 0.5 * (
            1 + np.cos(np.pi * step / max(updates - 1, 1))
        )
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
        optimizer.step()
        with torch.no_grad():
            decay = config["ema_decay"]
            for average, current in zip(ema.parameters(), model.parameters()):
                average.mul_(decay).add_(current, alpha=1 - decay)
            for average, current in zip(ema.buffers(), model.buffers()):
                average.copy_(current)
        history.append(dict(step=step + 1, loss=float(loss.detach()), learning_rate=rate))
        if step + 1 in requested or (step + 1) % config["save_every"] == 0:
            diagnostic = ema if config["weights"] == "ema" else model
            with torch.no_grad():
                history[-1]["validation_loss"] = float(
                    np.mean(
                        [
                            torch.mean((diagnostic((1 - t) * z + t * y, t) - (y - z)) ** 2).cpu().item()
                            for z, y, t in probes
                        ]
                    )
                )
        if step + 1 in checkpoints:
            frozen = copy.deepcopy(model if config["weights"] == "raw" else ema)
            Flow(frozen, model_config, mean, device="cpu", dtype="float32").save(output / f"step_{step + 1:05d}.pt")
        if (step + 1) % config["save_every"] == 0 or step + 1 == min(updates, stop_after or updates):
            temporary = progress.with_suffix(".tmp")
            torch.save(
                dict(
                    identity=identity,
                    step=step + 1,
                    model=model.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=optimizer.state_dict(),
                    history=history,
                ),
                temporary,
            )
            temporary.replace(progress)
            write_json(output / "history.json", history)
    if len(history) == updates:
        frozen = copy.deepcopy(model if config["weights"] == "raw" else ema)
        Flow(frozen, model_config, mean, device="cpu", dtype="float32").save(output / "flow.pt")
        write_json(
            output / "complete.json",
            dict(
                identity=identity,
                updates=updates,
                training_seed=training_seed,
                flow_sha256=file_hash(output / "flow.pt"),
            ),
        )
    return output
