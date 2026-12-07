"""Building blocks shared by the encoder, the decoder and the classification heads."""

from torch import Tensor, nn


def transformer(dim: int, depth: int, num_heads: int, mlp_ratio: float) -> nn.TransformerEncoder:
    """Pre-norm ViT block stack (LN -> MHSA -> LN -> GELU MLP) followed by a final LayerNorm."""
    layer = nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=num_heads,
        dim_feedforward=int(dim * mlp_ratio),
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)


def init_weights(module: nn.Module) -> None:
    """MAE initialisation: xavier-uniform for linear maps, zero biases.

    `nn.TransformerEncoder` deep-copies one layer, so every block starts identical
    unless it is re-initialised here.
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.MultiheadAttention):
        nn.init.xavier_uniform_(module.in_proj_weight)
        nn.init.zeros_(module.in_proj_bias)


class Readout(nn.Linear):
    """The last linear map of a network (pixels or logits), with a fixed output multiplier.

    The multiplier is 1 in the standard parametrization and 1/width_mult under muP.
    """

    def __init__(self, in_features: int, out_features: int, multiplier: float = 1.0):
        super().__init__(in_features, out_features)
        self.multiplier = multiplier

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x) * self.multiplier

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, multiplier={self.multiplier:g}"

