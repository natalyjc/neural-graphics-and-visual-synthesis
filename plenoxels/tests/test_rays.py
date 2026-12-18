import torch

from plenoxels_tiny.camera import generate_rays
from plenoxels_tiny.rays import intersect_aabb, sample_points


def test_intersect_aabb_hit_miss_and_axis_aligned_grazing():
    origins = torch.tensor(
        [
            [0.0, 0.0, -2.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.0, -2.0],
            [0.0, -2.0, 0.0],
        ]
    )
    directions = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )

    near, far, hit = intersect_aabb(origins, directions, (-1, -1, -1), (1, 1, 1))

    assert hit.tolist() == [True, False, True, True]
    assert torch.allclose(near[[0, 2, 3]], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(far[[0, 2, 3]], torch.tensor([3.0, 3.0, 3.0]))


def test_generate_rays_returns_unit_directions_and_camera_origins():
    intrinsics = torch.tensor([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])
    pose = torch.eye(4)

    origins, directions = generate_rays(3, 3, intrinsics, pose)

    assert origins.shape == directions.shape == (9, 3)
    assert torch.allclose(origins, torch.zeros_like(origins))
    assert torch.allclose(torch.linalg.vector_norm(directions, dim=-1), torch.ones(9))
    assert torch.equal(directions[4], torch.tensor([0.0, 0.0, -1.0]))


def test_sample_points_deterministic_centers_and_jittered_bounds():
    origins = torch.zeros((1, 3))
    directions = torch.tensor([[0.0, 0.0, 1.0]])
    near = torch.tensor([1.0])
    far = torch.tensor([3.0])

    points, distances = sample_points(origins, directions, near, far, 2)

    assert torch.allclose(distances, torch.tensor([[1.5, 2.5]]))
    assert torch.allclose(points[0, :, 2], distances[0])

    generator = torch.Generator().manual_seed(7)
    _, jittered = sample_points(
        origins, directions, near, far, 2, jitter=True, generator=generator
    )
    assert bool((jittered[:, :1] >= 1.0).all() and (jittered[:, :1] <= 2.0).all())
    assert bool((jittered[:, 1:] >= 2.0).all() and (jittered[:, 1:] <= 3.0).all())


def test_sample_points_rejects_miss_intervals():
    origins = torch.zeros((1, 3))
    directions = torch.tensor([[0.0, 0.0, 1.0]])
    try:
        sample_points(origins, directions, torch.tensor([2.0]), torch.tensor([1.0]), 4)
    except ValueError as error:
        assert "valid ray intervals" in str(error)
    else:
        raise AssertionError("invalid intervals must not be sampled")
