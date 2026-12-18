import torch

from plenoxels_tiny.grid import VoxelGrid


def test_grid_parameter_shapes_and_positive_density():
    grid = VoxelGrid(4, (-1, -1, -1), (1, 1, 1), sh_degree=2)

    assert grid.raw_density.shape == (1, 1, 4, 4, 4)
    assert grid.sh_coefficients.shape == (1, 27, 4, 4, 4)
    assert bool((grid.density() > 0).all())


def test_nearest_and_trilinear_queries_and_out_of_bounds_zero():
    grid = VoxelGrid(2, (-1, -1, -1), (1, 1, 1), sh_degree=0)
    with torch.no_grad():
        # Storage is [D, H, W]; x/y/z query coordinates address W/H/D.
        grid.raw_density[0, 0] = torch.tensor(
            [
                [[-4.0, -2.0], [0.0, 2.0]],
                [[4.0, 6.0], [8.0, 10.0]],
            ]
        )
        grid.sh_coefficients[0, :, 0, 0, 0] = torch.tensor([1.0, 2.0, 3.0])

    points = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    sigma, coefficients = grid.query(points, mode="trilinear")

    expected_center = torch.nn.functional.softplus(torch.tensor(3.0))
    assert torch.allclose(sigma[0, 0], expected_center)
    assert torch.equal(sigma[1], torch.zeros(1))
    assert torch.equal(coefficients[1], torch.zeros((3, 1)))
    assert coefficients.shape == (2, 3, 1)

    corner_sigma, _ = grid.query(torch.tensor([[-1.0, -1.0, -1.0]]), mode="nearest")
    assert torch.allclose(corner_sigma[0, 0], torch.nn.functional.softplus(torch.tensor(-4.0)))


def test_grid_rejects_unknown_interpolation_mode():
    grid = VoxelGrid(2, (-1, -1, -1), (1, 1, 1), sh_degree=0)
    try:
        grid.query(torch.zeros((1, 3)), mode="linear")
    except ValueError as error:
        assert "mode must be" in str(error)
    else:
        raise AssertionError("unknown interpolation modes must be rejected")


def test_nearest_interpolation_updates_voxels_but_not_query_coordinates():
    grid = VoxelGrid(3, (-1, -1, -1), (1, 1, 1), sh_degree=0)
    points = torch.tensor([[0.1, 0.1, 0.1]], requires_grad=True)

    sigma, coefficients = grid.query(points, mode="nearest")
    (sigma.sum() + coefficients.sum()).backward()

    assert grid.raw_density.grad is not None
    assert bool((grid.raw_density.grad != 0).any())
    assert grid.sh_coefficients.grad is not None
    assert bool((grid.sh_coefficients.grad != 0).any())
    assert torch.equal(points.grad, torch.zeros_like(points))
