import pytest
import torch

from plenoxels_tiny.sh import evaluate_color, real_sh_basis


@pytest.mark.parametrize(
    ("degree", "basis_count"),
    [(0, 1), (1, 4), (2, 9)],
)
def test_real_sh_basis_dimensions_and_direction_normalization(degree, basis_count):
    directions = torch.tensor([[0.0, 0.0, -2.0], [1.0, 2.0, 3.0]])

    basis = real_sh_basis(directions, degree)
    normalized_basis = real_sh_basis(torch.nn.functional.normalize(directions, dim=-1), degree)

    assert basis.shape == (2, basis_count)
    assert torch.allclose(basis, normalized_basis)


def test_degree_zero_color_is_constant_and_decoded_with_sigmoid():
    coefficients = torch.zeros((2, 3, 1))
    coefficients[:, :, 0] = torch.tensor([0.5, 0.0, -0.5])
    directions = torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])

    color = evaluate_color(coefficients, directions, degree=0)

    expected_logits = coefficients[:, :, 0] * 0.28209479177387814
    assert torch.allclose(color, torch.sigmoid(expected_logits))


def test_color_evaluation_broadcasts_one_direction_over_samples():
    coefficients = torch.zeros((2, 5, 3, 4))
    directions = torch.tensor([[[0.0, 0.0, -1.0]], [[0.0, 1.0, 0.0]]])

    color = evaluate_color(coefficients, directions, degree=1)

    assert color.shape == (2, 5, 3)
    assert torch.allclose(color, torch.full_like(color, 0.5))


def test_real_sh_rejects_zero_directions_and_unsupported_degrees():
    with pytest.raises(ValueError, match="nonzero"):
        real_sh_basis(torch.zeros((1, 3)), degree=0)
    with pytest.raises(ValueError, match="degree must"):
        real_sh_basis(torch.tensor([[0.0, 0.0, 1.0]]), degree=3)
