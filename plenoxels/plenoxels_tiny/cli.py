from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from .camera import generate_rays
from .config import DEFAULT_CONFIG, load_config
from .datasets import camera_intrinsics, load_tiny_nerf
from .grid import VoxelGrid
from .rays import intersect_aabb
from .training import train


def _grid_from_config(config: dict) -> VoxelGrid:
    scene = config["scene"]
    grid = config["grid"]
    return VoxelGrid(
        grid["resolution"],
        scene["bounds_min"],
        scene["bounds_max"],
        sh_degree=grid["sh_degree"],
        initial_raw_density=grid["initial_raw_density"],
    )


def _validate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    print(
        f"Configuration valid: {args.config} "
        f"(views={config['dataset']['max_views']}, "
        f"grid={config['grid']['resolution']}^3, "
        f"SH degree={config['grid']['sh_degree']})"
    )


def _check_grid(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    grid = _grid_from_config(config)
    lower = torch.tensor(config["scene"]["bounds_min"], dtype=torch.float32)
    upper = torch.tensor(config["scene"]["bounds_max"], dtype=torch.float32)
    center = (lower + upper) / 2
    outside = upper + 1
    points = torch.stack((center, lower, outside))
    sigma, coefficients = grid.query(points)
    if sigma.shape != (3, 1) or coefficients.shape != (3, 3, grid.basis_count):
        raise RuntimeError("grid query returned unexpected output shapes")
    if not bool(torch.isfinite(sigma).all() and torch.isfinite(coefficients).all()):
        raise RuntimeError("grid query returned non-finite values")
    if not bool((sigma[:2] >= 0).all()) or sigma[2, 0].detach().item() != 0:
        raise RuntimeError("density decoder or out-of-bounds behavior is invalid")
    print(
        f"Grid query OK: density shape={tuple(grid.raw_density.shape)}, "
        f"SH shape={tuple(grid.sh_coefficients.shape)}, "
        f"query shape={tuple(sigma.shape)}"
    )


def _inspect_data(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    dataset_config = config["dataset"]
    dataset_path = Path(dataset_config["path"])
    data = load_tiny_nerf(dataset_path, downsample=dataset_config["downsample"])
    train_count = dataset_config["max_views"]
    holdout_count = dataset_config["holdout_views"]
    if data.images.shape[0] < train_count + holdout_count:
        raise ValueError(
            f"dataset has {data.images.shape[0]} views; need at least "
            f"{train_count} training and {holdout_count} complete holdout view(s)"
        )

    height, width = data.images.shape[1:3]
    intrinsics = camera_intrinsics(height, width, data.focal)
    lower = config["scene"]["bounds_min"]
    upper = config["scene"]["bounds_max"]
    coverages = []
    for view_index in range(train_count):
        origins, directions = generate_rays(
            height, width, intrinsics, data.poses[view_index]
        )
        _, _, hit = intersect_aabb(origins, directions, lower, upper)
        coverages.append(float(hit.float().mean()))

    minimum = min(coverages)
    mean = sum(coverages) / len(coverages)
    print(
        f"Tiny-NeRF loaded: {data.images.shape[0]} views, "
        f"{height}x{width} images, focal={data.focal:.3f}"
    )
    print(
        f"Cube coverage across training views 0-{train_count - 1}: "
        f"min={minimum:.3f}, mean={mean:.3f}"
    )
    print(f"Reserved complete holdout view(s): {list(range(train_count, train_count + holdout_count))}")
    if minimum == 0:
        raise ValueError(
            "At least one training view has no rays intersecting the cube. "
            "Adjust scene.bounds_min/bounds_max in configs/default.yaml consistently."
        )


def _train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    train(config)


def _pilot_optimizer_sweep(_: argparse.Namespace) -> None:
    for optimizer in ("rmsprop", "sgd"):
        base = load_config(f"configs/ablation_optimizer_{optimizer}.yaml")
        for learning_rate in (0.001, 0.01, 0.05):
            config = deepcopy(base)
            config["training"].update(
                steps=100,
                eval_every=10,
                learning_rate=learning_rate,
                output_dir=f"outputs/pilot_{optimizer}_lr_{learning_rate:g}",
            )
            train(config)


def main() -> None:
    parser = argparse.ArgumentParser(prog="plenoxels-tiny")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "validate",
        "check-grid",
        "inspect-data",
        "train",
        "pilot-optimizer-sweep",
    ):
        command = commands.add_parser(name)
        command.set_defaults(
            handler={
                "validate": _validate,
                "check-grid": _check_grid,
                "inspect-data": _inspect_data,
                "train": _train,
                "pilot-optimizer-sweep": _pilot_optimizer_sweep,
            }[name]
        )
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
