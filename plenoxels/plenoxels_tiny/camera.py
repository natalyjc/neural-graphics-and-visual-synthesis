from __future__ import annotations

import torch


def generate_rays(height: int, width: int, intrinsics: torch.Tensor, 
                  camera_to_world: torch.Tensor, ) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate flattened world-space camera rays with unit directions.

    Pixel coordinates are integer-valued from the upper-left pixel at (0, 0).
    Camera coordinates follow the NeRF/OpenGL convention: +x is right, +y is
    up, and rays travel along -z. The returned arrays have shape
    [height * width, 3].
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must have shape [3, 3]")
    if camera_to_world.shape != (4, 4):
        raise ValueError("camera_to_world must have shape [4, 4]")
    if intrinsics.device != camera_to_world.device:
        raise ValueError("intrinsics and camera_to_world must be on the same device")
    if intrinsics.dtype != camera_to_world.dtype:
        raise ValueError("intrinsics and camera_to_world must have the same dtype")
    if not intrinsics.is_floating_point():
        raise ValueError("camera matrices must use a floating-point dtype")

    device = camera_to_world.device
    dtype = camera_to_world.dtype
    # 1. generate grid of pixel coordinates
    rows, columns = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    # 2. convert pixels to homogeneous coordinates (pixel -> 3d vector)
    pixels = torch.stack(
        (columns, rows, torch.ones_like(columns)), dim=-1
    ).reshape(-1, 3)
    # 3. apply camera instrinsics
    camera_directions = pixels @ torch.linalg.inv(intrinsics).T
    # 4. flip y and z coords since NeRF/OpenGL expects Y+, -Z
    # https://docs.nerf.studio/quickstart/data_conventions.html
    camera_directions[:, 1:] *= -1
    # 5. camera space directions -> world space directions
    directions = camera_directions @ camera_to_world[:3, :3].T
    # 6. normalize directions
    directions = torch.nn.functional.normalize(directions, dim=-1)
    # 7. calculate ray origins o
    origins = camera_to_world[:3, 3].expand_as(directions)
    # returns startings positions of all rays, normalized directions of all rays
    return origins, directions
