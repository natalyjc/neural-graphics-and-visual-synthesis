from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


class VoxelGrid(nn.Module):
    """Explicit density and RGB spherical-harmonic coefficient grids."""

    def __init__(
        self,
        resolution: int | tuple[int, int, int],
        bounds_min: tuple[float, float, float] | list[float],
        bounds_max: tuple[float, float, float] | list[float],
        *,
        sh_degree: int = 2,
        initial_raw_density: float = -4.0,
    ) -> None:
        super().__init__()
        if isinstance(resolution, int):
            depth = height = width = resolution
        else:
            if len(resolution) != 3:
                raise ValueError("resolution must be an int or a [D, H, W] tuple")
            depth, height, width = resolution
        if min(depth, height, width) <= 0:
            raise ValueError("grid dimensions must be positive")
        if sh_degree < 0:
            raise ValueError("sh_degree must be nonnegative")
        if len(bounds_min) != 3 or len(bounds_max) != 3:
            raise ValueError("bounds must each contain three xyz coordinates")
        lower = torch.tensor(bounds_min, dtype=torch.float32)
        upper = torch.tensor(bounds_max, dtype=torch.float32)
        if not bool(torch.all(upper > lower)):
            raise ValueError("each bounds_max coordinate must exceed bounds_min")

        basis_count = (sh_degree + 1) ** 2
        self.sh_degree = sh_degree
        self.basis_count = basis_count
        self.raw_density = nn.Parameter(
            torch.full((1, 1, depth, height, width), initial_raw_density)
        )
        self.sh_coefficients = nn.Parameter(
            torch.zeros((1, 3 * basis_count, depth, height, width))
        )
        self.register_buffer("bounds_min", lower)
        self.register_buffer("bounds_max", upper)

    def density(self) -> torch.Tensor:
        """Decode raw density with softplus, producing nonnegative sigma."""
        return F.softplus(self.raw_density)

    def query(
        self,
        points: torch.Tensor,
        *,
        mode: Literal["nearest", "trilinear"] = "trilinear",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query sigma [..., 1] and RGB SH coefficients [..., 3, B].

        Points may have any leading shape as long as their final dimension is
        xyz. The two supported modes are nearest-neighbor and trilinear.
        """
        if mode not in ("nearest", "trilinear"):
            raise ValueError("mode must be 'nearest' or 'trilinear'")
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError("points must have shape [..., 3]")
        if points.device != self.raw_density.device:
            raise ValueError("points and voxel parameters must be on the same device")
        if points.dtype != self.raw_density.dtype:
            raise ValueError("points and voxel parameters must use the same dtype")

        leading_shape = points.shape[:-1]
        flat_points = points.reshape(-1, 3)
        extent = self.bounds_max - self.bounds_min
        normalized = 2 * (flat_points - self.bounds_min) / extent - 1
        grid = normalized.reshape(1, -1, 1, 1, 3)
        sample_mode = "nearest" if mode == "nearest" else "bilinear"

        raw_density = F.grid_sample(
            self.raw_density,
            grid,
            mode=sample_mode,
            padding_mode="zeros",
            align_corners=True,
        ).reshape(1, 1, -1).squeeze(0).transpose(0, 1)
        coefficients = F.grid_sample(
            self.sh_coefficients,
            grid,
            mode=sample_mode,
            padding_mode="zeros",
            align_corners=True,
        ).reshape(1, 3 * self.basis_count, -1).squeeze(0).transpose(0, 1)

        inside = ((normalized >= -1) & (normalized <= 1)).all(dim=-1, keepdim=True)
        sigma = F.softplus(raw_density)
        sigma = torch.where(inside, sigma, torch.zeros_like(sigma))
        coefficients = torch.where(inside, coefficients, torch.zeros_like(coefficients))

        sigma = sigma.reshape(*leading_shape, 1)
        coefficients = coefficients.reshape(*leading_shape, 3, self.basis_count)
        return sigma, coefficients
