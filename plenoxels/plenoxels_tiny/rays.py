from __future__ import annotations

import torch


def intersect_aabb(
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    bounds_min: torch.Tensor | tuple[float, float, float],
    bounds_max: torch.Tensor | tuple[float, float, float],
    *,
    t_min: float = 0.0,
    t_max: float = float("inf"),
    parallel_epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Intersect unit rays with an axis-aligned box using the slab method.

    Returns ``(near, far, hit)`` with one value per ray. Tangential contact is
    a hit. Parallel axes impose no interval constraint when the origin lies
    within that slab, and invalidate the ray when it lies outside it.
    """
    if ray_origins.shape != ray_directions.shape or ray_origins.shape[-1] != 3:
        raise ValueError("ray origins and directions must have matching [..., 3] shapes")
    if not ray_origins.is_floating_point() or ray_directions.dtype != ray_origins.dtype:
        raise ValueError("ray origins and directions must use the same floating-point dtype")
    if ray_directions.device != ray_origins.device:
        raise ValueError("ray origins and directions must be on the same device")
    if t_min > t_max:
        raise ValueError("t_min must be less than or equal to t_max")

    lower = torch.as_tensor(bounds_min, dtype=ray_origins.dtype, device=ray_origins.device)
    upper = torch.as_tensor(bounds_max, dtype=ray_origins.dtype, device=ray_origins.device)
    if lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("bounds_min and bounds_max must each have shape [3]")
    if not bool(torch.all(upper > lower)):
        raise ValueError("each bounds_max coordinate must exceed bounds_min")

    parallel = ray_directions.abs() <= parallel_epsilon
    parallel_outside = parallel & (
        (ray_origins < lower) | (ray_origins > upper)
    )
    safe_directions = torch.where(parallel, torch.ones_like(ray_directions), ray_directions)
    first = (lower - ray_origins) / safe_directions
    second = (upper - ray_origins) / safe_directions
    axis_near = torch.minimum(first, second)
    axis_far = torch.maximum(first, second)
    axis_near = torch.where(parallel, -torch.inf, axis_near)
    axis_far = torch.where(parallel, torch.inf, axis_far)

    near = axis_near.amax(dim=-1).clamp_min(t_min)
    far = axis_far.amin(dim=-1).clamp_max(t_max)
    nonzero_direction = ray_directions.abs().amax(dim=-1) > parallel_epsilon
    hit = (far >= near) & ~parallel_outside.any(dim=-1) & nonzero_direction
    return near, far, hit


def sample_points(
    ray_origins: torch.Tensor,
    ray_directions: torch.Tensor,
    t_near: torch.Tensor,
    t_far: torch.Tensor,
    num_samples: int,
    *,
    jitter: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample points in valid ray intervals; directions must be unit length.

    Deterministic samples are the centers of equal-sized intervals. With
    ``jitter=True``, one independent uniform sample is drawn inside each
    interval. Returns points [rays, samples, 3] and distances [rays, samples].
    """
    if ray_origins.ndim != 2 or ray_origins.shape[-1] != 3:
        raise ValueError("ray_origins must have shape [rays, 3]")
    if ray_directions.shape != ray_origins.shape:
        raise ValueError("ray_directions must have the same shape as ray_origins")
    if not ray_origins.is_floating_point():
        raise ValueError("ray origins and directions must use a floating-point dtype")
    if t_near.shape != (ray_origins.shape[0],) or t_far.shape != t_near.shape:
        raise ValueError("t_near and t_far must each have shape [rays]")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if ray_directions.device != ray_origins.device or t_near.device != ray_origins.device:
        raise ValueError("rays and interval tensors must be on the same device")
    if not (
        ray_directions.dtype == ray_origins.dtype == t_near.dtype == t_far.dtype
    ):
        raise ValueError("rays and interval tensors must use the same dtype")
    if not bool(torch.all(torch.isfinite(t_near) & torch.isfinite(t_far) & (t_far >= t_near))):
        raise ValueError("sampling requires finite, valid ray intervals")
    direction_lengths = torch.linalg.vector_norm(ray_directions, dim=-1)
    if not bool(torch.allclose(direction_lengths, torch.ones_like(direction_lengths), atol=1e-4)):
        raise ValueError("ray_directions must be unit length")

    edges = torch.arange(
        num_samples + 1, device=ray_origins.device, dtype=ray_origins.dtype
    ) / num_samples
    if jitter:
        random_values = torch.rand(
            (ray_origins.shape[0], num_samples),
            device=ray_origins.device,
            dtype=ray_origins.dtype,
            generator=generator,
        )
        fractions = edges[:-1] + random_values * (edges[1:] - edges[:-1])
    else:
        fractions = (edges[:-1] + edges[1:]) / 2

    distances = t_near[:, None] + (
        t_far - t_near
    )[:, None] * fractions
    points = ray_origins[:, None, :] + distances[..., None] * ray_directions[:, None, :]
    return points, distances
