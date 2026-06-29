import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size

        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        """
        x : (B, C, H, W)
        """

        B, C, H, W = x.shape

        if H != self.img_size or W != self.img_size:
            raise ValueError(
                f"Expected image size ({self.img_size}, {self.img_size}), "
                f"got ({H}, {W})"
            )

        # (B, embed_dim, H/P, W/P)
        x = self.proj(x)

        # (B, embed_dim, N)
        x = x.flatten(2)

        # (B, N, embed_dim)
        x = x.transpose(1, 2)

        return x