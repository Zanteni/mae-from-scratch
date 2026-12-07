"""Stateless tensor operations shared by the encoder, the decoder and the loss."""

import torch
import torch.nn.functional as F
from torch import Tensor


def patchify(images: Tensor, patch_size: int) -> Tensor:
    """(B, C, H, W) -> (B, N, C*P*P). Patch order matches the Conv2d patch embedding."""
    return F.unfold(images, kernel_size=patch_size, stride=patch_size).transpose(1, 2)


def unpatchify(patches: Tensor, patch_size: int, image_size: int) -> Tensor:
    """Inverse of `patchify`: (B, N, C*P*P) -> (B, C, H, W)."""
    return F.fold(
        patches.transpose(1, 2), output_size=image_size, kernel_size=patch_size, stride=patch_size
    )


def sincos_pos_embed_2d(dim: int, grid_size: int) -> Tensor:
    """Fixed 2-D sine-cosine position embedding, shape (1, 1 + grid_size**2, dim).

    Half of the channels encode the row, half the column. Slot 0 is an all-zero
    embedding reserved for the [CLS] token, as in the MAE paper.
    """
    if dim % 4:
        raise ValueError(f"embedding dim must be divisible by 4, got {dim}")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float64) / (dim // 4))
    rows, cols = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")

    def encode(positions: Tensor) -> Tensor:
        angles = positions.flatten().double()[:, None] * omega[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    grid = torch.cat([encode(rows), encode(cols)], dim=1)
    cls = torch.zeros(1, dim, dtype=grid.dtype)
    return torch.cat([cls, grid]).float().unsqueeze(0)
