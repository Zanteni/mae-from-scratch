import torch
import torch.nn as nn
from components.patch_embed import PatchEmbed
from models.encoder import MAEEncoder
from models.decoder import MAEDecoder


class MAE(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        # Encoder
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        # Decoder
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        # Shared
        mlp_ratio=4.0,
        mask_ratio=0.75,
        qkv_bias=True,
    ):
        super().__init__()

        assert img_size % patch_size == 0, \
            "img_size must be divisible by patch_size"

        self.patch_size = patch_size
        self.in_channels = in_channels
        num_patches = (img_size // patch_size) ** 2

        # ----------------------------------------
        # Patch embedding
        # ----------------------------------------
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=encoder_embed_dim,
        )

        # ----------------------------------------
        # Encoder
        # ----------------------------------------
        self.encoder = MAEEncoder(
            num_patches=num_patches,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            mask_ratio=mask_ratio,
            qkv_bias=qkv_bias,
        )

        # ----------------------------------------
        # Decoder
        # ----------------------------------------
        self.decoder = MAEDecoder(
            num_patches=num_patches,
            encoder_embed_dim=encoder_embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            patch_size=patch_size,
            in_channels=in_channels,
            qkv_bias=qkv_bias,
        )

    def patchify(self, imgs):
        """
        imgs : (B, C, H, W)
        Returns: (B, N, patch_size**2 * C)  — ground truth pixel patches
        """
        P = self.patch_size
        C = self.in_channels
        B, _, H, W = imgs.shape

        # (B, C, H/P, P, W/P, P)
        x = imgs.reshape(B, C, H // P, P, W // P, P)
        # (B, H/P, W/P, P, P, C)
        x = x.permute(0, 2, 4, 3, 5, 1)
        # (B, N, patch_dim)
        x = x.reshape(B, (H // P) * (W // P), P * P * C)
        return x
    def unpatchify(self, x):
        """
        x : (B, N, P*P*C)
        returns : (B, C, H, W)
        """
        P = self.patch_size
        C = self.in_channels
        B = x.shape[0]
        h = w = int(x.shape[1] ** 0.5)  # 8
    
        # reverse of: x.reshape(B, h*w, P*P*C)
        x = x.reshape(B, h, w, P, P, C)
        # reverse of: x.permute(0, 2, 4, 3, 5, 1) → (B, h, w, P, P, C)
        # original was (B, C, h, P, w, P) → permute(0,2,4,3,5,1)
        x = x.permute(0, 5, 1, 3, 2, 4)  # → (B, C, h, P, w, P)
        x = x.reshape(B, C, h * P, w * P)
        return x
    def forward(self, imgs):
        """
        imgs : (B, C, H, W)

        Returns:
            loss       : scalar MSE on masked patches only
            pred       : (B, N, patch_dim)  — predictions for all patches
            mask       : (B, N)  — binary mask, 1 = masked patch
        """
        # ----------------------------------------
        # Patch embed
        # ----------------------------------------
        x = self.patch_embed(imgs)                  # (B, N, D_enc)

        # ----------------------------------------
        # Encode (with masking)
        # ----------------------------------------
        latent, ids_restore, ids_mask = self.encoder(x)

        # ----------------------------------------
        # Decode
        # ----------------------------------------
        pred = self.decoder(latent, ids_restore)    # (B, N, patch_dim)

        # ----------------------------------------
        # Build binary mask tensor (for loss)
        # 1 = masked, 0 = visible
        # ----------------------------------------
        B, N, _ = pred.shape
        mask = torch.zeros(B, N, device=imgs.device)
        mask.scatter_(1, ids_mask, 1.0)             # (B, N)

        # ----------------------------------------
        # MSE loss on masked patches only (He et al.)
        # ----------------------------------------
        target = self.patchify(imgs)                # (B, N, patch_dim)
        loss = (pred - target) ** 2                 # (B, N, patch_dim)
        loss = loss.mean(dim=-1)                    # (B, N)
        loss = (loss * mask).sum() / mask.sum()     # scalar

        return loss, pred, mask