from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = Path("configs/default.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping")

    required_sections = {"dataset", "scene", "sampling", "grid"}
    missing = required_sections - config.keys()
    if missing:
        raise ValueError(f"{config_path} is missing sections: {', '.join(sorted(missing))}")

    dataset = config["dataset"]
    sampling = config["sampling"]
    grid = config["grid"]
    scene = config["scene"]
    if dataset.get("name") != "tiny_nerf":
        raise ValueError("dataset.name must be 'tiny_nerf'")
    if not isinstance(dataset.get("path"), str) or not dataset["path"]:
        raise ValueError("dataset.path must be a non-empty path")
    for key in ("max_views", "holdout_views", "downsample"):
        if not isinstance(dataset.get(key), int) or dataset[key] <= 0:
            raise ValueError(f"dataset.{key} must be a positive integer")
    if dataset.get("max_views") <= dataset.get("holdout_views"):
        raise ValueError("dataset.max_views must exceed dataset.holdout_views")
    if not isinstance(sampling.get("samples_per_ray"), int) or sampling["samples_per_ray"] <= 0:
        raise ValueError("sampling.samples_per_ray must be a positive integer")
    if not isinstance(grid.get("resolution"), int) or grid["resolution"] <= 0:
        raise ValueError("grid.resolution must be a positive integer")
    if not isinstance(grid.get("sh_degree"), int) or grid["sh_degree"] not in (0, 1, 2):
        raise ValueError("grid.sh_degree must be 0, 1, or 2")
    if grid.get("interpolation_mode", "trilinear") not in ("nearest", "trilinear"):
        raise ValueError("grid.interpolation_mode must be 'nearest' or 'trilinear'")
    lower = scene.get("bounds_min")
    upper = scene.get("bounds_max")
    if (
        not isinstance(lower, list)
        or not isinstance(upper, list)
        or len(lower) != 3
        or len(upper) != 3
        or any(not isinstance(low, (int, float)) or not isinstance(high, (int, float)) or high <= low
               for low, high in zip(lower, upper, strict=True))
    ):
        raise ValueError("scene.bounds_min/max must define increasing xyz bounds")
    if not isinstance(sampling.get("jitter"), bool):
        raise ValueError("sampling.jitter must be true or false")
    training = config.get("training", {})
    if training.get("optimizer", "rmsprop") not in ("rmsprop", "sgd"):
        raise ValueError("training.optimizer must be 'rmsprop' or 'sgd'")
    coarse_to_fine = training.get("coarse_to_fine", {})
    if not isinstance(coarse_to_fine, dict):
        raise ValueError("training.coarse_to_fine must be a mapping")
    if not isinstance(coarse_to_fine.get("enabled", False), bool):
        raise ValueError("training.coarse_to_fine.enabled must be true or false")
    if coarse_to_fine.get("enabled", False):
        initial_resolution = coarse_to_fine.get("initial_resolution")
        upsample_step = coarse_to_fine.get("upsample_step")
        learning_rate_scale = coarse_to_fine.get("learning_rate_scale", 0.5)
        steps = training.get("steps")
        if (
            not isinstance(initial_resolution, int)
            or not 0 < initial_resolution < grid["resolution"]
            or not isinstance(steps, int)
            or not isinstance(upsample_step, int)
            or not 1 <= upsample_step <= steps
            or not isinstance(learning_rate_scale, (int, float))
            or learning_rate_scale <= 0
        ):
            raise ValueError("training.coarse_to_fine has an invalid schedule")
    return config
