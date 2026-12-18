from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from .camera import generate_rays
from .datasets import TinyNeRFData, camera_intrinsics, load_tiny_nerf
from .grid import VoxelGrid
from .rays import intersect_aabb
from .rendering import render_rays


def _make_optimizer(
    parameters: Any, optimizer_name: str, learning_rate: float
) -> torch.optim.Optimizer:
    if optimizer_name == "rmsprop":
        return torch.optim.RMSprop(parameters, lr=learning_rate)
    if optimizer_name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate)
    raise ValueError(f"unsupported optimizer: {optimizer_name}")


def _upsample_grid(grid: VoxelGrid, resolution: int) -> None:
    """Trilinearly upsample the learned raw parameters, not decoded sigma."""
    with torch.no_grad():
        density = F.interpolate(
            grid.raw_density, size=(resolution,) * 3, mode="trilinear",
            align_corners=True,
        )
        coefficients = F.interpolate(
            grid.sh_coefficients, size=(resolution,) * 3, mode="trilinear",
            align_corners=True,
        )
    grid.raw_density = torch.nn.Parameter(density)
    grid.sh_coefficients = torch.nn.Parameter(coefficients)


@dataclass(frozen=True)
class RaySet:
    origins: torch.Tensor
    directions: torch.Tensor
    t_near: torch.Tensor
    t_far: torch.Tensor
    colors: torch.Tensor


def _view_rays(
    data: TinyNeRFData,
    view_index: int,
    intrinsics: torch.Tensor,
    bounds_min: list[float],
    bounds_max: list[float],
) -> tuple[RaySet, torch.Tensor]:
    image = data.images[view_index]
    height, width = image.shape[:2]
    origins, directions = generate_rays(
        height, width, intrinsics, data.poses[view_index]
    )
    t_near, t_far, hit = intersect_aabb(
        origins, directions, bounds_min, bounds_max
    )
    flat_colors = image.reshape(-1, 3)
    hit_rays = RaySet(
        origins[hit],
        directions[hit],
        t_near[hit],
        t_far[hit],
        flat_colors[hit],
    )
    return hit_rays, hit


def _tv_l1(tensor: torch.Tensor) -> torch.Tensor:
    """Mean absolute first differences, summed across D/H/W, on raw values."""
    terms = []
    for axis in (-3, -2, -1):
        if tensor.shape[axis] > 1:
            terms.append(
                (tensor.narrow(axis, 1, tensor.shape[axis] - 1)
                 - tensor.narrow(axis, 0, tensor.shape[axis] - 1))
                .abs()
                .mean()
            )
    if not terms:
        return tensor.new_zeros(())
    return torch.stack(terms).sum()


@torch.no_grad()
def _render_view(
    grid: VoxelGrid,
    data: TinyNeRFData,
    view_index: int,
    intrinsics: torch.Tensor,
    bounds_min: list[float],
    bounds_max: list[float],
    *,
    device: torch.device,
    num_samples: int,
    sh_degree: int,
    interpolation_mode: str,
    background: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    hit_rays, hit = _view_rays(
        data, view_index, intrinsics, bounds_min, bounds_max
    )
    hit_rays = RaySet(*(value.to(device) for value in (
        hit_rays.origins,
        hit_rays.directions,
        hit_rays.t_near,
        hit_rays.t_far,
        hit_rays.colors,
    )))
    height, width = data.images.shape[1:3]
    prediction = background.expand(height * width, 3).clone()
    if hit_rays.origins.shape[0]:
        rgb, _, _ = render_rays(
            grid,
            hit_rays.origins,
            hit_rays.directions,
            hit_rays.t_near,
            hit_rays.t_far,
            num_samples,
            sh_degree=sh_degree,
            jitter=False,
            background=background,
            interpolation_mode=interpolation_mode,
        )
        prediction[hit.to(device)] = rgb
    return (
        prediction.reshape(height, width, 3),
        data.images[view_index].to(device),
    )


def _save_image(path: Path, image: torch.Tensor) -> None:
    array = (
        image.detach()
        .clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    Image.fromarray(array, mode="RGB").save(path)


def _evaluate_holdout(
    grid: VoxelGrid,
    data: TinyNeRFData,
    holdout_indices: range,
    intrinsics: torch.Tensor,
    config: dict[str, Any],
    device: torch.device,
    background: torch.Tensor,
    output_dir: Path | None = None,
) -> float:
    scene = config["scene"]
    sampling = config["sampling"]
    grid_config = config["grid"]
    squared_error = 0.0
    value_count = 0
    first_images: tuple[torch.Tensor, torch.Tensor] | None = None
    for view_index in holdout_indices:
        prediction, target = _render_view(
            grid,
            data,
            view_index,
            intrinsics,
            scene["bounds_min"],
            scene["bounds_max"],
            device=device,
            num_samples=sampling["samples_per_ray"],
            sh_degree=grid_config["sh_degree"],
            interpolation_mode=grid_config.get("interpolation_mode", "trilinear"),
            background=background,
        )
        squared_error += F.mse_loss(prediction, target, reduction="sum").item()
        value_count += target.numel()
        if first_images is None:
            first_images = prediction, target

    if value_count == 0:
        raise ValueError("holdout set contains no pixels")
    mse = squared_error / value_count
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    if output_dir is not None and first_images is not None:
        prediction, target = first_images
        _save_image(output_dir / "heldout_target.png", target)
        _save_image(output_dir / "heldout_prediction.png", prediction)
        _save_image(output_dir / "heldout_absolute_error.png", (target - prediction).abs())
    return psnr


def train(config: dict[str, Any]) -> Path:
    """Train a voxel grid with random ray minibatches and RMSProp."""
    dataset_config = config["dataset"]
    scene = config["scene"]
    sampling = config["sampling"]
    grid_config = config["grid"]
    training = config["training"]
    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_name = training["device"]
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    data = load_tiny_nerf(
        dataset_config["path"], downsample=dataset_config["downsample"]
    )
    training_count = dataset_config["max_views"]
    holdout_count = dataset_config["holdout_views"]
    total_views = data.images.shape[0]
    if total_views < training_count + holdout_count:
        raise ValueError(
            f"dataset has {total_views} views; need at least "
            f"{training_count} training and {holdout_count} holdout view(s)"
        )
    intrinsics = camera_intrinsics(
        data.images.shape[1], data.images.shape[2], data.focal
    )

    training_rays = [
        _view_rays(data, i, intrinsics, scene["bounds_min"], scene["bounds_max"])[0]
        for i in range(training_count)
    ]
    origins = torch.cat([rays.origins for rays in training_rays]).to(device)
    directions = torch.cat([rays.directions for rays in training_rays]).to(device)
    t_near = torch.cat([rays.t_near for rays in training_rays]).to(device)
    t_far = torch.cat([rays.t_far for rays in training_rays]).to(device)
    targets = torch.cat([rays.colors for rays in training_rays]).to(device)
    if origins.shape[0] == 0:
        raise ValueError("no training rays intersect the configured reconstruction cube")

    coarse_to_fine = training.get("coarse_to_fine", {})
    coarse_enabled = coarse_to_fine.get("enabled", False)
    if coarse_enabled:
        initial_resolution = coarse_to_fine["initial_resolution"]
        upsample_step = coarse_to_fine["upsample_step"]
        learning_rate_scale = coarse_to_fine.get("learning_rate_scale", 0.5)
    else:
        initial_resolution = grid_config["resolution"]
    grid = VoxelGrid(
        initial_resolution,
        scene["bounds_min"],
        scene["bounds_max"],
        sh_degree=grid_config["sh_degree"],
        initial_raw_density=grid_config["initial_raw_density"],
    ).to(device)
    optimizer_name = training.get("optimizer", "rmsprop")
    optimizer = _make_optimizer(
        grid.parameters(), optimizer_name, training["learning_rate"]
    )
    background = torch.tensor(
        training["background"], dtype=torch.float32, device=device
    )
    output_dir = Path(training["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    metrics_path = output_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    parameter_count = sum(parameter.numel() for parameter in grid.parameters())
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in grid.parameters()
    )
    # Parameters and gradients, plus RMSProp state when used; excludes activations.
    optimizer_state_copies = 1 if optimizer_name == "rmsprop" else 0
    approximate_memory_mb = (
        (2 + optimizer_state_copies) * parameter_bytes / (1024**2)
    )
    holdout_indices = range(training_count, training_count + holdout_count)
    started = time.perf_counter()
    last_loss = float("nan")
    last_eval_step = 0

    for step in range(1, training["steps"] + 1):
        if coarse_enabled and step == upsample_step:
            _upsample_grid(grid, grid_config["resolution"])
            optimizer = _make_optimizer(
                grid.parameters(),
                optimizer_name,
                training["learning_rate"] * learning_rate_scale,
            )
            parameter_count = sum(parameter.numel() for parameter in grid.parameters())
            parameter_bytes = sum(
                parameter.numel() * parameter.element_size()
                for parameter in grid.parameters()
            )
            approximate_memory_mb = (
                (2 + optimizer_state_copies) * parameter_bytes / (1024**2)
            )
        ray_indices = torch.randint(
            origins.shape[0], (training["batch_size"],), device=device
        )
        prediction, _, _ = render_rays(
            grid,
            origins[ray_indices],
            directions[ray_indices],
            t_near[ray_indices],
            t_far[ray_indices],
            sampling["samples_per_ray"],
            sh_degree=grid_config["sh_degree"],
            jitter=sampling["jitter"],
            background=background,
            interpolation_mode=grid_config.get("interpolation_mode", "trilinear"),
        )
        reconstruction_loss = F.mse_loss(prediction, targets[ray_indices])
        density_tv = _tv_l1(grid.raw_density)
        sh_tv = _tv_l1(grid.sh_coefficients)
        loss = (
            reconstruction_loss
            + training["tv_density_weight"] * density_tv
            + training["tv_sh_weight"] * sh_tv
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().item())

        if step % training["eval_every"] == 0 or step == training["steps"]:
            heldout_psnr = _evaluate_holdout(
                grid,
                data,
                holdout_indices,
                intrinsics,
                config,
                device,
                background,
            )
            elapsed = time.perf_counter() - started
            with torch.no_grad():
                active_fraction = float(
                    (grid.density() > training["active_sigma_threshold"])
                    .float()
                    .mean()
                    .item()
                )
            record = {
                "step": step,
                "training_loss": last_loss,
                "heldout_psnr_db": heldout_psnr,
                "elapsed_seconds": elapsed,
                "parameter_count": parameter_count,
                "approximate_model_memory_mb": approximate_memory_mb,
                "active_voxel_fraction": active_fraction,
            }
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(
                f"step={step} loss={last_loss:.6f} "
                f"heldout_psnr={heldout_psnr:.2f}dB "
                f"active_voxels={active_fraction:.3f} "
                f"elapsed={elapsed:.1f}s"
            )
            last_eval_step = step

    final_psnr = _evaluate_holdout(
        grid,
        data,
        holdout_indices,
        intrinsics,
        config,
        device,
        background,
        output_dir=output_dir,
    )
    if last_eval_step != training["steps"]:
        elapsed = time.perf_counter() - started
        with torch.no_grad():
            active_fraction = float(
                (grid.density() > training["active_sigma_threshold"])
                .float()
                .mean()
                .item()
            )
        record = {
            "step": training["steps"],
            "training_loss": last_loss,
            "heldout_psnr_db": final_psnr,
            "elapsed_seconds": elapsed,
            "parameter_count": parameter_count,
            "approximate_model_memory_mb": approximate_memory_mb,
            "active_voxel_fraction": active_fraction,
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    torch.save(
        {
            "state_dict": grid.state_dict(),
            "config": config,
            "final_heldout_psnr_db": final_psnr,
        },
        output_dir / "model.pt",
    )
    print(
        f"completed: {training['steps']} steps, "
        f"heldout_psnr={final_psnr:.2f}dB, "
        f"parameters={parameter_count}, "
        f"approx_model_memory={approximate_memory_mb:.2f}MiB, "
        f"runtime={time.perf_counter() - started:.1f}s"
    )
    return output_dir
