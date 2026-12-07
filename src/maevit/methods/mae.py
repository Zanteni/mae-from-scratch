"""Self-supervised pre-training: Masked Autoencoder (He et al., 2021)."""

from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor

from maevit.methods.base import BaseModule, OptimConfig
from maevit.methods.callbacks import EncoderCheckpoint, ReconstructionLogger
from maevit.methods.parametrization import Parametrization, StandardParametrization
from maevit.models import MAEDecoder, RandomMasking, ViTEncoder, mae_loss
from maevit.ops import patchify, unpatchify


class MAEPretrainer(BaseModule):
    """Mask most patches, encode the visible ones, reconstruct the pixels of the rest.

    Only `encoder` is kept after pre-training; the decoder exists to define the task.
    """

    def __init__(
        self,
        encoder: ViTEncoder,
        mask_ratio: float = 0.75,
        decoder_dim: int = 256,
        decoder_depth: int = 4,
        decoder_heads: int = 8,
        optim: OptimConfig = OptimConfig(),
        parametrization: Parametrization = StandardParametrization(),
    ):
        super().__init__(optim, parametrization)
        self.save_hyperparameters(ignore=["encoder"])
        self.encoder = encoder
        self.masking = RandomMasking(mask_ratio)
        self.decoder = MAEDecoder(
            grid_size=encoder.grid_size,
            patch_dim=encoder.in_chans * encoder.patch_size**2,
            encoder_dim=encoder.embed_dim,
            embed_dim=decoder_dim,
            depth=decoder_depth,
            num_heads=decoder_heads,
            readout_multiplier=parametrization.readout_multiplier(encoder.embed_dim),
        )

    @property
    def width(self) -> int:
        return self.encoder.embed_dim

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Returns per-patch pixel predictions (B, N, patch_dim) and the mask (B, N), 1 = masked."""
        visible, mask, ids_restore = self.masking(self.encoder.tokenize(images))
        pred = self.decoder(self.encoder.encode(visible), ids_restore)
        return pred, mask

    def shared_step(self, batch: Any, stage: str) -> dict[str, Any]:
        images = batch[0]
        pred, mask = self(images)
        return {"loss": mae_loss(pred, images, mask, self.encoder.patch_size)}

    @torch.no_grad()
    def reconstruct(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """(masked input, reconstruction with visible patches pasted back), both (B, C, H, W).

        The model predicts per-patch normalised pixels; for display they are mapped
        back with the true mean/std of each target patch.
        """
        pred, mask = self(images)
        target = patchify(images, self.encoder.patch_size)
        mean = target.mean(dim=-1, keepdim=True)
        std = (target.var(dim=-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
        mask = mask[..., None]
        size, patch = self.encoder.image_size, self.encoder.patch_size
        masked = unpatchify(target * (1 - mask), patch, size)
        reconstruction = unpatchify(target * (1 - mask) + (pred * std + mean) * mask, patch, size)
        return masked, reconstruction

    def configure_callbacks(self) -> list[L.Callback]:
        return [
            ModelCheckpoint(dirpath=f"{self.trainer.default_root_dir}/checkpoints", save_last=True),
            EncoderCheckpoint(),
            ReconstructionLogger(),
        ]
