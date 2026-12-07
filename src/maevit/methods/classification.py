"""Downstream evaluation protocols on top of any `Backbone`.

    ImageClassifier   backbone + linear head, everything trained
    ├── LinearProbe   frozen backbone, BatchNorm + linear head   (quality of the features)
    └── FineTune      layer-wise lr decay over the backbone       (quality as an initialisation)

"From scratch" is not a class: it is `FineTune` given a randomly initialised backbone.
"""

from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor, nn
from torchmetrics.classification import MulticlassAccuracy

from maevit.methods.base import BaseModule, OptimConfig
from maevit.methods.parametrization import Parametrization, StandardParametrization
from maevit.models import Backbone, Readout


class ImageClassifier(BaseModule):
    def __init__(
        self,
        backbone: Backbone,
        num_classes: int,
        label_smoothing: float = 0.0,
        optim: OptimConfig = OptimConfig(),
        parametrization: Parametrization = StandardParametrization(),
    ):
        super().__init__(optim, parametrization)
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        self.head = self.build_head(backbone.embed_dim, num_classes)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.train_acc, self.val_acc, self.test_acc = (MulticlassAccuracy(num_classes) for _ in range(3))

    @property
    def width(self) -> int:
        return self.backbone.embed_dim

    def build_head(self, embed_dim: int, num_classes: int) -> nn.Module:
        head = Readout(embed_dim, num_classes, self.parametrization.readout_multiplier(embed_dim))
        nn.init.trunc_normal_(head.weight, std=2e-5)
        nn.init.zeros_(head.bias)
        return head

    def features(self, images: Tensor) -> Tensor:
        return self.backbone(images)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.features(images))

    def shared_step(self, batch: Any, stage: str) -> dict[str, Any]:
        images, labels = batch
        logits = self(images)
        accuracy = getattr(self, f"{stage}_acc")
        accuracy(logits, labels)
        return {"loss": self.criterion(logits, labels), "acc": accuracy}

    def predict_step(self, batch: Any, batch_idx: int) -> Tensor:
        return self(batch[0]).softmax(dim=-1)

    def configure_callbacks(self) -> list[L.Callback]:
        return [
            ModelCheckpoint(
                dirpath=f"{self.trainer.default_root_dir}/checkpoints",
                monitor="val/acc",
                mode="max",
                save_last=True,
            )
        ]


class LinearProbe(ImageClassifier):
    """Train only a linear classifier on frozen features (MAE paper, Sec. 4 / App. A.2)."""

    def __init__(self, backbone: Backbone, num_classes: int, optim: OptimConfig = OptimConfig()):
        super().__init__(backbone, num_classes, optim=optim)
        self.backbone.requires_grad_(False)

    def build_head(self, embed_dim: int, num_classes: int) -> nn.Module:
        return nn.Sequential(nn.BatchNorm1d(embed_dim, affine=False), super().build_head(embed_dim, num_classes))

    @torch.no_grad()
    def features(self, images: Tensor) -> Tensor:
        return self.backbone(images)

    def train(self, mode: bool = True) -> "LinearProbe":
        """The frozen backbone always runs in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self


class FineTune(ImageClassifier):
    """Train everything; deeper backbone layers get larger learning rates.

    Parameter at depth `i` of `L` gets `lr * layer_decay ** (L + 1 - i)`; the head
    gets the full `lr`. `layer_decay=1.0` is plain fine-tuning (use it from scratch).
    """

    def __init__(
        self,
        backbone: Backbone,
        num_classes: int,
        layer_decay: float = 0.75,
        label_smoothing: float = 0.1,
        optim: OptimConfig = OptimConfig(),
        parametrization: Parametrization = StandardParametrization(),
    ):
        super().__init__(backbone, num_classes, label_smoothing, optim, parametrization)
        self.layer_decay = layer_decay

    def lr_scale(self, name: str) -> float:
        top = self.backbone.num_layers + 1
        depth = self.backbone.layer_id(name.removeprefix("backbone.")) if name.startswith("backbone.") else top
        return self.layer_decay ** (top - depth)
