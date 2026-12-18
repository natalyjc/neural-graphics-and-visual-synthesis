from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class TinyNeRFData:
    images: torch.Tensor
    poses: torch.Tensor
    focal: float


def load_tiny_nerf(path: str | Path, *, downsample: int = 1,) -> TinyNeRFData:
    """Load the standard Tiny-NeRF NPZ arrays and optionally stride-downsample."""
    if downsample <= 0:
        raise ValueError("downsample must be positive")
    dataset_path = Path(path)
    with np.load(dataset_path) as data:
        required = {"images", "poses", "focal"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(
                f"{dataset_path} is missing NPZ arrays: {', '.join(sorted(missing))}"
            )
        images = np.array(data["images"])
        poses = np.array(data["poses"])
        focal_value = np.asarray(data["focal"])

    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("images must have shape [views, height, width, 3]")
    if poses.shape != (images.shape[0], 4, 4):
        raise ValueError("poses must have shape [views, 4, 4] matching images")
    if focal_value.size != 1 or not np.isfinite(focal_value).all() or focal_value.item() <= 0:
        raise ValueError("focal must contain one positive finite value")
    if images.shape[1] < downsample or images.shape[2] < downsample:
        raise ValueError("downsample cannot exceed image height or width")

    if np.issubdtype(images.dtype, np.integer):
        images = images.astype(np.float32) / 255.0
    else:
        images = images.astype(np.float32)
    images = images[:, ::downsample, ::downsample, :]
    poses = poses.astype(np.float32)
    if not np.isfinite(images).all() or not np.isfinite(poses).all():
        raise ValueError("images and poses must contain finite values")
    if images.min() < 0 or images.max() > 1:
        raise ValueError("floating-point images must be normalized to [0, 1]")

    return TinyNeRFData(
        images=torch.from_numpy(images.copy()),
        poses=torch.from_numpy(poses.copy()),
        focal=float(focal_value.item()) / downsample,
    )


def camera_intrinsics(height: int, width: int, focal: float) -> torch.Tensor:
    """Create centered pinhole intrinsics for a downsampled Tiny-NeRF image."""
    if height <= 0 or width <= 0 or focal <= 0:
        raise ValueError("height, width, and focal must be positive")
    return torch.tensor(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
