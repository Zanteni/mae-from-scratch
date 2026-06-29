import torch
import torch.nn as nn
from layers.block import Block
from positionembedding.learnable import LearnablePosEmbedding


class MAEDecoder(nn.Module):
    def __init__(
        self,
        num_patches,        # N total (masked + visible)
        encoder_embed_dim=768,
        decoder_embed_dim=512,
        depth=8,
        num_heads=16,
        mlp_ratio=4.0,
        patch_size=16,
        in_channels=3,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        mlp_drop=0.0,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.in_channels = in_channels
        patch_dim = patch_size * patch_size * in_channels

        # ----------------------------------------
        # Project encoder dim → decoder dim
        # ----------------------------------------
        self.embed = nn.Linear(
            encoder_embed_dim,
            decoder_embed_dim,
            bias=True,
        )

        # ----------------------------------------
        # Learnable mask token (one shared vector)
        # ----------------------------------------
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, decoder_embed_dim)
        )

        # ----------------------------------------
        # Positional encoding (full sequence, +1 cls)
        # ----------------------------------------
        self.pos_embed = LearnablePosEmbedding(
            num_patches=num_patches + 1,
            embed_dim=decoder_embed_dim,
        )

        # ----------------------------------------
        # Transformer blocks
        # ----------------------------------------
        self.blocks = nn.ModuleList([
            Block(
                embed_dim=decoder_embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                mlp_drop=mlp_drop,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(decoder_embed_dim)

        # ----------------------------------------
        # Prediction head: decoder_dim → pixel values
        # ----------------------------------------
        self.pred = nn.Linear(
            decoder_embed_dim,
            patch_dim,
            bias=True,
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, latent, ids_restore):
        """
        latent     : (B, 1+N_vis, D_enc)  — encoder output (cls + visible)
        ids_restore: (B, N)                — to unshuffle back to original order

        Returns:
            pred : (B, N, patch_dim)  — predicted pixel values for ALL patches
        """
        B = latent.shape[0]
        N = ids_restore.shape[1]              # total patches

        # ----------------------------------------
        # Project to decoder dim
        # ----------------------------------------
        x = self.embed(latent)                # (B, 1+N_vis, D_dec)

        # ----------------------------------------
        # Separate cls token from patch tokens
        # ----------------------------------------
        cls = x[:, :1, :]                    # (B, 1, D_dec)
        x_vis = x[:, 1:, :]                  # (B, N_vis, D_dec)
        N_vis = x_vis.shape[1]
        N_mask = N - N_vis

        # ----------------------------------------
        # Expand mask tokens
        # ----------------------------------------
        mask_tokens = self.mask_token.expand(B, N_mask, -1)  # (B, N_mask, D_dec)

        # ----------------------------------------
        # Concatenate visible + mask tokens,
        # then unshuffle to original patch order
        # ----------------------------------------
        x_full = torch.cat([x_vis, mask_tokens], dim=1)      # (B, N, D_dec)

        x_full = torch.gather(
            x_full,
            dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[-1]),
        )                                                      # (B, N, D_dec)

        # ----------------------------------------
        # Re-attach cls token, add positional encoding
        # ----------------------------------------
        x_full = torch.cat([cls, x_full], dim=1)              # (B, 1+N, D_dec)
        x_full = x_full + self.pos_embed()                    # (B, 1+N, D_dec)

        # ----------------------------------------
        # Transformer blocks
        # ----------------------------------------
        for block in self.blocks:
            x_full = block(x_full)

        x_full = self.norm(x_full)

        # ----------------------------------------
        # Predict: drop cls token, apply head
        # ----------------------------------------
        pred = self.pred(x_full[:, 1:, :])                    # (B, N, patch_dim)

        return pred