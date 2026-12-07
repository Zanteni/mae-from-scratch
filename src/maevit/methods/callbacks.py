"""Callbacks that MAE pre-training attaches to itself (see `MAEPretrainer.configure_callbacks`)."""

from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.loggers import WandbLogger
from torchvision.utils import make_grid


class EncoderCheckpoint(L.Callback):
    """After every epoch, write the encoder alone to `<default_root_dir>/<filename>`.

    This file is the hand-off to downstream work: `ViTEncoder.from_pretrained(path)`.
    """

    def __init__(self, filename: str = "encoder.pt"):
        self.filename = filename

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.is_global_zero:
            pl_module.encoder.save_pretrained(Path(trainer.default_root_dir) / self.filename)


class ReconstructionLogger(L.Callback):
    """Log a grid (original / masked input / reconstruction) to W&B from the first val batch."""

    def __init__(self, num_images: int = 8, every_n_epochs: int = 5):
        self.num_images = num_images
        self.every_n_epochs = every_n_epochs

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        loggers = [logger for logger in trainer.loggers if isinstance(logger, WandbLogger)]
        if batch_idx or trainer.sanity_checking or trainer.current_epoch % self.every_n_epochs or not loggers:
            return
        images = batch[0][: self.num_images]
        masked, reconstruction = pl_module.reconstruct(images)
        rows = trainer.datamodule.denormalize(torch.cat([images, masked, reconstruction]))
        grid = make_grid(rows, nrow=len(images))
        for logger in loggers:
            logger.log_image("val/reconstruction", [grid], step=trainer.global_step)
