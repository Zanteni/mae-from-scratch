"""How initialisation scale and per-parameter learning rates depend on model width.

Standard parametrization (SP): the optimal learning rate drifts as the model gets
wider, so every width must be tuned separately.

Maximal Update Parametrization (muP, Yang et al. 2022, "Tensor Programs V"),
Adam variant, relative to a base width (width_mult = width / base_width):

    parameter                                  init          Adam lr          output
    input layer (patch embedding), biases,     unchanged     lr               -
      norms, [CLS]/mask tokens
    hidden matrices (2-D, both dims ~ width)   ~ 1/fan_in    lr / width_mult  -
    readout (last linear layer)                unchanged     lr               x 1/width_mult

Attention keeps its 1/sqrt(head_dim) scale: widths are grown by adding heads at
a fixed head_dim, for which this is equivalent to muP's 1/d rule.
With these rules the best learning rate found at `base_width` transfers to wider models.
"""

from abc import ABC, abstractmethod

from torch import nn

from maevit.models import Readout


class Parametrization(ABC):
    @abstractmethod
    def readout_multiplier(self, width: int) -> float:
        """Constant multiplying the output of every `Readout`."""

    @abstractmethod
    def lr_scales(self, model: nn.Module, width: int) -> dict[int, float]:
        """Learning-rate multiplier per parameter, keyed by `id(param)`; absent means 1."""


class StandardParametrization(Parametrization):
    def readout_multiplier(self, width: int) -> float:
        return 1.0

    def lr_scales(self, model: nn.Module, width: int) -> dict[int, float]:
        return {}


class MuP(Parametrization):
    def __init__(self, base_width: int = 128):
        self.base_width = base_width

    def width_mult(self, width: int) -> float:
        return width / self.base_width

    def readout_multiplier(self, width: int) -> float:
        return 1.0 / self.width_mult(width)

    def lr_scales(self, model: nn.Module, width: int) -> dict[int, float]:
        readout = {id(p) for module in model.modules() if isinstance(module, Readout) for p in module.parameters()}
        scale = 1.0 / self.width_mult(width)
        return {id(p): scale for p in model.parameters() if p.ndim == 2 and id(p) not in readout}
