"""MAE-specific modules: random masking, the lightweight decoder and the loss."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from maevit.models.layers import Readout, init_weights, transformer
from maevit.ops import patchify, sincos_pos_embed_2d


class RandomMasking(nn.Module):
    """Keep a random subset of tokens per sample (argsort of uniform noise)."""

    def __init__(self, mask_ratio: float = 0.75):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        tokens: (B, N, D)
        returns visible (B, N_keep, D), mask (B, N) with 1 = masked, ids_restore (B, N)
        """
        B, N, D = tokens.shape
        n_keep = int(N * (1 - self.mask_ratio))
        ids_shuffle = torch.rand(B, N, device=tokens.device).argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)

        visible = tokens.gather(1, ids_shuffle[:, :n_keep, None].expand(-1, -1, D))
        mask = torch.ones(B, N, device=tokens.device)
        mask[:, :n_keep] = 0
        return visible, mask.gather(1, ids_restore), ids_restore


class MAEDecoder(nn.Module):
    """Re-inserts learnable mask tokens, then predicts the pixels of every patch."""

    def __init__(
        self,
        grid_size: int,
        patch_dim: int,
        encoder_dim: int,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        readout_multiplier: float = 1.0,
    ):
        super().__init__()
        self.embed = nn.Linear(encoder_dim, embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_embed", sincos_pos_embed_2d(embed_dim, grid_size), persistent=False)
        self.blocks = transformer(embed_dim, depth, num_heads, mlp_ratio)
        self.head = Readout(embed_dim, patch_dim, readout_multiplier)

        self.apply(init_weights)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, latent: Tensor, ids_restore: Tensor) -> Tensor:
        """
        latent: (B, 1 + N_keep, D_enc) encoder output, [CLS] first
        ids_restore: (B, N) permutation back to the original patch order
        returns (B, N, patch_dim) predicted pixels for every patch
        """
        x = self.embed(latent)
        cls, visible = x[:, :1], x[:, 1:]
        B, N = ids_restore.shape
        mask_tokens = self.mask_token.expand(B, N - visible.shape[1], -1)
        x = torch.cat([visible, mask_tokens], dim=1)
        x = x.gather(1, ids_restore[..., None].expand(-1, -1, x.shape[-1]))
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        return self.head(self.blocks(x)[:, 1:])


def mae_loss(pred: Tensor, images: Tensor, mask: Tensor, patch_size: int) -> Tensor:
    """MSE against per-patch normalised pixels, averaged over masked patches only."""
    target = patchify(images, patch_size)
    target = F.layer_norm(target, target.shape[-1:], eps=1e-6)
    per_patch = F.mse_loss(pred, target, reduction="none").mean(dim=-1)
    return (per_patch * mask).sum() / mask.sum()
