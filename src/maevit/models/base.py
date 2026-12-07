"""The contract every backbone must satisfy to be used by the downstream tasks."""

from abc import ABC, abstractmethod

from torch import Tensor, nn


class Backbone(nn.Module, ABC):
    """An image encoder that maps a batch of images to one feature vector per image.

    Downstream tasks (`ImageClassifier` and its subclasses) depend only on this
    interface, so any encoder that implements it can be probed or fine-tuned.
    """

    embed_dim: int
    num_layers: int = 0

    @abstractmethod
    def forward(self, images: Tensor) -> Tensor:
        """(B, C, H, W) -> (B, embed_dim)."""

    def layer_id(self, param_name: str) -> int:
        """Depth index of a parameter, in [0, num_layers + 1]. Used for layer-wise lr decay."""
        return self.num_layers + 1
