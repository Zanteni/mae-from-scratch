import torch


class MultiHeadAttention(torch.nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()

        assert embed_dim % num_heads == 0, \
            "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Separate projections
        self.q = torch.nn.Linear(
            embed_dim,
            embed_dim,
            bias=qkv_bias,
        )

        self.k = torch.nn.Linear(
            embed_dim,
            embed_dim,
            bias=qkv_bias,
        )

        self.v = torch.nn.Linear(
            embed_dim,
            embed_dim,
            bias=qkv_bias,
        )

        self.attn_drop = torch.nn.Dropout(attn_drop)

        self.proj = torch.nn.Linear(
            embed_dim,
            embed_dim,
        )

        self.proj_drop = torch.nn.Dropout(proj_drop)

    def forward(self, x):
        """
        x: (B, N, D)
        """

        B, N, D = x.shape

        # --------------------
        # Q, K, V projections
        # --------------------
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        # --------------------
        # Split into heads
        # (B, N, D)
        # -> (B, H, N, Dh)
        # --------------------
        q = q.reshape(
            B,
            N,
            self.num_heads,
            self.head_dim,
        ).permute(0, 2, 1, 3)

        k = k.reshape(
            B,
            N,
            self.num_heads,
            self.head_dim,
        ).permute(0, 2, 1, 3)

        v = v.reshape(
            B,
            N,
            self.num_heads,
            self.head_dim,
        ).permute(0, 2, 1, 3)

        # --------------------
        # Attention scores
        # (B,H,N,N)
        # --------------------
        attn = (
            q @ k.transpose(-2, -1)
        ) * self.scale

        # --------------------
        # Softmax
        # --------------------
        attn = torch.softmax(
            attn,
            dim=-1,
        )

        attn = self.attn_drop(attn)

        # --------------------
        # Attention output
        # (B,H,N,Dh)
        # --------------------
        x = attn @ v

        # --------------------
        # Merge heads
        # (B,H,N,Dh)
        # -> (B,N,D)
        # --------------------
        x = x.permute(
            0,
            2,
            1,
            3,
        ).reshape(
            B,
            N,
            D,
        )

        # --------------------
        # Output projection
        # --------------------
        x = self.proj(x)
        x = self.proj_drop(x)

        return x

    def __call__(self, x):
        return self.forward(x)