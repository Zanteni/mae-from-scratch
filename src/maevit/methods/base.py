"""Training contract shared by pre-training and every downstream protocol."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import lightning as L
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from maevit.methods.parametrization import Parametrization, StandardParametrization


@dataclass(frozen=True)
class OptimConfig:
    """AdamW with linear warm-up then cosine decay, stepped every iteration.

    The actual learning rate follows the MAE scaling rule
    `lr = base_lr * global_batch_size / 256`, so a config gives the same
    recipe on 1 GPU, 2 GPUs or with gradient accumulation.
    """

    base_lr: float = 1.5e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_epochs: int = 10


def no_weight_decay(name: str, param: Tensor) -> bool:
    """Biases, norm weights and learned tokens are not decayed."""
    return param.ndim <= 1 or name.endswith("token")


class BaseModule(L.LightningModule, ABC):
    """Subclasses implement `shared_step` and `width`; logging, optimiser and schedule live here.

    A parameter's learning rate is `lr * parametrization scale * lr_scale(name)`:
    the parametrization decides how lr depends on width (SP or muP), and
    `lr_scale` is the hook for subclasses that need per-layer rates.
    """

    def __init__(
        self, optim: OptimConfig = OptimConfig(), parametrization: Parametrization = StandardParametrization()
    ):
        super().__init__()
        self.optim = optim
        self.parametrization = parametrization

    @property
    @abstractmethod
    def width(self) -> int:
        """Model width used by the parametrization (the encoder embedding dim)."""

    @abstractmethod
    def shared_step(self, batch: Any, stage: str) -> dict[str, Any]:
        """Return the values to log for this batch; must contain `loss`."""

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        metrics = self.shared_step(batch, "train")
        self.log_dict({f"train/{k}": v for k, v in metrics.items()}, on_step=True, on_epoch=True, prog_bar=True)
        return metrics["loss"]

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        metrics = self.shared_step(batch, "val")
        self.log_dict({f"val/{k}": v for k, v in metrics.items()}, prog_bar=True, sync_dist=True)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        metrics = self.shared_step(batch, "test")
        self.log_dict({f"test/{k}": v for k, v in metrics.items()}, sync_dist=True)

    def lr_scale(self, name: str) -> float:
        """Extra learning-rate multiplier for one parameter; 1 by default."""
        return 1.0

    def param_groups(self) -> list[dict[str, Any]]:
        """Trainable parameters grouped by (learning-rate scale, weight decay)."""
        width_scales = self.parametrization.lr_scales(self, self.width)
        groups: dict[tuple[float, float], dict[str, Any]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            scale = width_scales.get(id(param), 1.0) * self.lr_scale(name)
            decay = 0.0 if no_weight_decay(name, param) else self.optim.weight_decay
            group = groups.setdefault((scale, decay), {"params": [], "lr_scale": scale, "weight_decay": decay})
            group["params"].append(param)
        return list(groups.values())

    def configure_optimizers(self) -> dict[str, Any]:
        trainer = self.trainer
        global_batch = trainer.datamodule.batch_size * trainer.world_size * trainer.accumulate_grad_batches
        lr = self.optim.base_lr * global_batch / 256

        groups = self.param_groups()
        for group in groups:
            group["lr"] = lr * group.pop("lr_scale", 1.0)
        optimizer = AdamW(groups, lr=lr, betas=self.optim.betas, weight_decay=self.optim.weight_decay)

        total = trainer.estimated_stepping_batches
        warmup = total * self.optim.warmup_epochs // max(trainer.max_epochs, 1)

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))

        scheduler = LambdaLR(optimizer, schedule)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
