from __future__ import annotations

from typing import Literal, TypeAlias

import torch

from .grid import VoxelGrid
from .rays import sample_points
from .sh import evaluate_color

Background: TypeAlias = torch.Tensor | tuple[float, float, float] | list[float]


def volume_render(
    sigma: torch.Tensor,
    sample_rgb: torch.Tensor,
    delta: torch.Tensor,
    background: Background = (1.0, 1.0, 1.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composite ordered ray samples with stable exclusive transmittance.

    ``sigma`` and ``delta`` have shape [..., samples] (or a trailing singleton
    channel); RGB has shape [..., samples, 3]. Returns ray RGB, sample weights,
    and accumulated opacity. Alpha is evaluated as ``-expm1(-sigma*delta)``;
    its survival log is cumulatively summed before exponentiation.
    """
    if sigma.ndim == sample_rgb.ndim and sigma.shape[-1] == 1:
        sigma = sigma.squeeze(-1)
    if delta.ndim == sigma.ndim + 1 and delta.shape[-1] == 1:
        delta = delta.squeeze(-1)
    if sigma.ndim < 1 or sample_rgb.shape != (*sigma.shape, 3):
        raise ValueError("sample_rgb must have shape [..., samples, 3]")
    if sigma.shape[-1] == 0:
        raise ValueError("at least one sample is required")
    if sigma.device != sample_rgb.device or sigma.device != delta.device:
        raise ValueError("sigma, sample_rgb, and delta must be on the same device")
    if not sigma.is_floating_point():
        raise ValueError("sigma, sample_rgb, and delta must use a floating-point dtype")
    if sigma.dtype != sample_rgb.dtype or sigma.dtype != delta.dtype:
        raise ValueError("sigma, sample_rgb, and delta must use the same dtype")
    if not bool(torch.isfinite(sigma).all() and torch.isfinite(sample_rgb).all()):
        raise ValueError("sigma and sample_rgb must be finite")
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("delta must be finite")
    if not bool((sigma >= 0).all() and (delta >= 0).all()):
        raise ValueError("sigma and delta must be nonnegative")
    try:
        delta = torch.broadcast_to(delta, sigma.shape)
    except RuntimeError as error:
        raise ValueError("delta must broadcast to sigma") from error

    background_tensor = torch.as_tensor(
        background, device=sample_rgb.device, dtype=sample_rgb.dtype
    )
    if background_tensor.shape != (3,):
        raise ValueError("background must contain exactly three RGB values")
    if not bool(torch.isfinite(background_tensor).all()):
        raise ValueError("background must be finite")

    epsilon = torch.finfo(sigma.dtype).eps
    optical_thickness = (sigma * delta).clamp_max(-torch.log(torch.tensor(
        epsilon, dtype=sigma.dtype, device=sigma.device
    )))
    alpha = (-torch.expm1(-optical_thickness)).clamp(0.0, 1.0 - epsilon)
    log_survival = torch.log1p(-alpha)
    exclusive_log_transmittance = torch.cat(
        (
            torch.zeros_like(log_survival[..., :1]),
            torch.cumsum(log_survival, dim=-1)[..., :-1],
        ),
        dim=-1,
    )
    transmittance = torch.exp(exclusive_log_transmittance)
    weights = transmittance * alpha
    weight_sum = weights.sum(dim=-1, keepdim=True)
    # Keep the conservation invariant exact even under floating-point rounding.
    weights = weights / weight_sum.clamp_min(1.0)
    opacity = weights.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
    rgb = (weights[..., None] * sample_rgb).sum(dim=-2)
    rgb = rgb + (1.0 - opacity) * background_tensor
    return rgb, weights, opacity


def render_rays(
    grid: VoxelGrid,
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    t_near: torch.Tensor,
    t_far: torch.Tensor,
    num_samples: int,
    *,
    sh_degree: int,
    jitter: bool,
    background: Background,
    generator: torch.Generator | None = None,
    interpolation_mode: Literal["nearest", "trilinear"] = "trilinear",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points, _ = sample_points(
        ray_origins,
        ray_directions,
        t_near,
        t_far,
        num_samples,
        jitter=jitter,
        generator=generator,
    )
    sigma, coefficients = grid.query(points, mode=interpolation_mode)
    sample_rgb = evaluate_color(
        coefficients, ray_directions[:, None, :], sh_degree
    )
    interval_length = ((t_far - t_near) / num_samples)[:, None]
    delta = interval_length.expand(-1, num_samples)
    return volume_render(sigma[..., 0], sample_rgb, delta, background)
