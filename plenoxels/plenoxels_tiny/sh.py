from __future__ import annotations

import torch
import torch.nn.functional as F


_C0 = 0.28209479177387814
_C1 = 0.4886025119029199
_C2 = 1.0925484305920792
_C3 = 0.31539156525252005
_C4 = 0.5462742152960396


def real_sh_basis(view_directions: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate orthonormal real SH through degree 2 in a fixed xyz convention.

    Directions are normalized internally. Coefficients are ordered by degree,
    then m=-l,...,+l. The basis is:
    Y00; (C1*y, C1*z, C1*x);
    (C2*x*y, C2*y*z, C3*(3*z^2-1), C2*x*z, C4*(x^2-y^2)).
    """
    if degree not in (0, 1, 2):
        raise ValueError("degree must be 0, 1, or 2")
    if view_directions.ndim < 1 or view_directions.shape[-1] != 3:
        raise ValueError("view_directions must have shape [..., 3]")
    if not view_directions.is_floating_point():
        raise ValueError("view_directions must use a floating-point dtype")
    lengths = torch.linalg.vector_norm(view_directions, dim=-1, keepdim=True)
    if not bool(torch.all(lengths > torch.finfo(view_directions.dtype).eps)):
        raise ValueError("view_directions must be nonzero")
    x, y, z = F.normalize(view_directions, dim=-1).unbind(dim=-1)
    basis = [_C0 * torch.ones_like(x)]
    if degree >= 1:
        basis.extend((_C1 * y, _C1 * z, _C1 * x))
    if degree >= 2:
        basis.extend(
            (
                _C2 * x * y,
                _C2 * y * z,
                _C3 * (3 * z.square() - 1),
                _C2 * x * z,
                _C4 * (x.square() - y.square()),
            )
        )
    return torch.stack(basis, dim=-1)


def evaluate_color(
    coefficients: torch.Tensor,
    view_directions: torch.Tensor,
    degree: int,
) -> torch.Tensor:
    """Evaluate RGB SH coefficients and decode linear outputs with sigmoid.

    Coefficients have shape [..., 3, (degree+1)^2]. Directions may broadcast
    across the coefficient leading dimensions, e.g. [rays, 1, 3] for samples.
    """
    if coefficients.ndim < 2 or coefficients.shape[-2] != 3:
        raise ValueError("coefficients must have shape [..., 3, B]")
    expected_basis_count = (degree + 1) ** 2 if degree in (0, 1, 2) else -1
    if coefficients.shape[-1] != expected_basis_count:
        raise ValueError(
            f"degree {degree} requires {expected_basis_count} SH coefficients"
        )
    basis = real_sh_basis(view_directions, degree)
    try:
        logits = (coefficients * basis.unsqueeze(-2)).sum(dim=-1)
    except RuntimeError as error:
        raise ValueError("view directions must broadcast to coefficient samples") from error
    return torch.sigmoid(logits)
