"""Vision Transformer encoder: the reusable backbone produced by MAE pre-training."""

import re
from os import PathLike
from pathlib import Path

import torch
from torch import Tensor, nn

from maevit.models.base import Backbone
from maevit.models.layers import init_weights, transformer
from maevit.ops import sincos_pos_embed_2d


class ViTEncoder(Backbone):
    """ViT with a [CLS] token and fixed 2-D sin-cos position embeddings.

    The forward pass is split in two so that MAE can drop tokens in between:
    `tokenize` (patch embedding + position) and `encode` (prepend [CLS] + blocks).
    """

    def __init__(
        self,
        image_size: int = 96,
        patch_size: int = 8,
        in_chans: int = 3,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        if image_size % patch_size:
            raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}")
        self.config = dict(
            image_size=image_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.num_layers = depth
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size**2

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", sincos_pos_embed_2d(embed_dim, self.grid_size), persistent=False)
        self.blocks = transformer(embed_dim, depth, num_heads, mlp_ratio)

        # patch_embed keeps PyTorch's default init (variance ~ 1/fan_in, independent of
        # width), which is what muP requires of input layers.
        self.apply(init_weights)
        nn.init.normal_(self.cls_token, std=0.02)

    def tokenize(self, images: Tensor) -> Tensor:
        """(B, C, H, W) -> (B, N, D) patch tokens with position embeddings."""
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        return tokens + self.pos_embed[:, 1:]

    def encode(self, tokens: Tensor) -> Tensor:
        """(B, n, D) any subset of patch tokens -> (B, 1 + n, D), [CLS] first."""
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(tokens.shape[0], -1, -1)
        return self.blocks(torch.cat([cls, tokens], dim=1))

    def forward_features(self, images: Tensor) -> Tensor:
        """(B, C, H, W) -> (B, 1 + N, D) all token features, [CLS] first."""
        return self.encode(self.tokenize(images))

    def forward(self, images: Tensor) -> Tensor:
        """(B, C, H, W) -> (B, D) the [CLS] feature."""
        return self.forward_features(images)[:, 0]

    def layer_id(self, param_name: str) -> int:
        block = re.match(r"blocks\.layers\.(\d+)\.", param_name)
        if block:
            return int(block[1]) + 1
        if param_name.startswith(("patch_embed", "cls_token")):
            return 0
        return self.num_layers + 1

    def save_pretrained(self, path: str | PathLike) -> None:
        """Write architecture + weights to one file readable by `from_pretrained`. Creates missing folders."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def from_pretrained(cls, path: str | PathLike) -> "ViTEncoder":
        """Rebuild an encoder saved by `save_pretrained` (e.g. the MAE pre-training output)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        encoder = cls(**checkpoint["config"])
        encoder.load_state_dict(checkpoint["state_dict"])
        return encoder
