import torch
import torch.nn as nn
from layers.block import Block
from positionembedding.learnable import LearnablePosEmbedding


class MAEEncoder(nn.Module):
    def __init__(
        self,
        num_patches,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        mask_ratio=0.75,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        mlp_drop=0.0,
    ):
        super().__init__()

        self.mask_ratio = mask_ratio
        self.embed_dim = embed_dim

        # ----------------------------------------
        # CLS token
        # ----------------------------------------
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # ----------------------------------------
        # Positional encoding (learnable)
        # +1 for cls token
        # ----------------------------------------
        self.pos_embed = LearnablePosEmbedding(
            num_patches=num_patches + 1,
            embed_dim=embed_dim,
        )

        # ----------------------------------------
        # Transformer blocks
        # ----------------------------------------
        self.blocks = nn.ModuleList([
            Block(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                mlp_drop=mlp_drop,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def random_masking(self, x):
        """
        x : (B, N, D)  — patch embeddings, no cls token yet

        Returns:
            x_visible  : (B, N_vis, D)   — unmasked patches only
            ids_restore: (B, N)           — permutation to restore original order
            ids_mask   : (B, N_mask)      — indices of masked patches
        """
        B, N, D = x.shape
        N_keep = int(N * (1 - self.mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :N_keep]
        ids_mask = ids_shuffle[:, N_keep:]

        x_visible = torch.gather(
            x,
            dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D),
        )

        return x_visible, ids_restore, ids_mask

    def forward(self, x):
        """
        x : (B, N, D)  — output of PatchEmbed

        Returns:
            latent     : (B, 1+N_vis, D)  — cls + visible patch features
            ids_restore: (B, N)
            ids_mask   : (B, N_mask)
        """
        B, N, D = x.shape

        pe = self.pos_embed()                         # (1, N+1, D)

        # ----------------------------------------
        # Add positional encoding to patches
        # ----------------------------------------
        x = x + pe[:, 1:, :]

        # ----------------------------------------
        # Mask: keep only visible patches
        # ----------------------------------------
        x, ids_restore, ids_mask = self.random_masking(x)

        # ----------------------------------------
        # Prepend CLS token (with its pos embed)
        # ----------------------------------------
        cls = self.cls_token.expand(B, -1, -1)
        cls = cls + pe[:, :1, :]
        x = torch.cat([cls, x], dim=1)               # (B, 1+N_vis, D)

        # ----------------------------------------
        # Transformer blocks
        # ----------------------------------------
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return x, ids_restore, ids_mask