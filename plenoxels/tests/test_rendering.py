import torch

from plenoxels_tiny.grid import VoxelGrid
from plenoxels_tiny.rendering import render_rays, volume_render


def test_volume_render_matches_alpha_transmittance_and_white_background():
    sigma = torch.tensor([[0.5, 1.0]])
    delta = torch.tensor([[1.0, 2.0]])
    colors = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])

    rgb, weights, opacity = volume_render(sigma, colors, delta)

    alpha = 1 - torch.exp(-sigma * delta)
    expected_weights = torch.cat(
        (torch.ones_like(alpha[:, :1]), 1 - alpha[:, :1]), dim=1
    ) * alpha
    expected_opacity = expected_weights.sum(dim=-1, keepdim=True)
    expected_rgb = (expected_weights[..., None] * colors).sum(dim=1)
    expected_rgb += 1 - expected_opacity
    assert torch.allclose(weights, expected_weights, atol=1e-6)
    assert torch.allclose(opacity, expected_opacity, atol=1e-6)
    assert torch.allclose(rgb, expected_rgb, atol=1e-6)
    assert bool((weights.sum(dim=-1) <= 1).all())


def test_volume_render_zero_density_returns_background_and_high_density_is_stable():
    colors = torch.zeros((2, 4, 3))
    background = torch.tensor([0.25, 0.5, 0.75])
    rgb, weights, opacity = volume_render(
        torch.zeros((2, 4)),
        colors,
        torch.ones((2, 4)),
        background,
    )
    assert torch.allclose(rgb, background.expand_as(rgb))
    assert torch.equal(weights, torch.zeros_like(weights))
    assert torch.equal(opacity, torch.zeros_like(opacity))

    dense_rgb, dense_weights, dense_opacity = volume_render(
        torch.full((2, 4), 1e6),
        torch.ones((2, 4, 3)),
        torch.ones((2, 4)),
    )
    assert bool(torch.isfinite(dense_rgb).all())
    assert bool(torch.isfinite(dense_weights).all())
    assert bool((dense_weights.sum(dim=-1) <= 1).all())
    assert bool((dense_opacity <= 1).all())


def test_render_rays_connects_sampling_grid_sh_and_compositor():
    grid = VoxelGrid(3, (-1, -1, -1), (1, 1, 1), sh_degree=0)
    origins = torch.tensor([[0.0, 0.0, 2.0]])
    directions = torch.tensor([[0.0, 0.0, -1.0]])
    near = torch.tensor([1.0])
    far = torch.tensor([3.0])

    rgb, weights, opacity = render_rays(
        grid,
        origins,
        directions,
        near,
        far,
        4,
        sh_degree=0,
        jitter=False,
        background=(1.0, 1.0, 1.0),
    )

    assert rgb.shape == (1, 3)
    assert weights.shape == (1, 4)
    assert opacity.shape == (1, 1)
    assert bool(torch.isfinite(rgb).all())
    assert bool((weights.sum(dim=-1) <= 1).all())
    rgb.sum().backward()
    assert grid.raw_density.grad is not None
    assert grid.sh_coefficients.grad is not None
    assert bool(torch.isfinite(grid.raw_density.grad).all())
    assert bool(torch.isfinite(grid.sh_coefficients.grad).all())
