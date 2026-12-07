"""`maevit {fit,validate,test,predict} -c config.yaml`: every run is a YAML file.

The YAML picks the `BaseModule` and `VisionDataModule` subclasses by `class_path`,
so the code never branches on "which experiment is this".
"""

import lightning as L
import torch
from lightning.pytorch.cli import LightningCLI, SaveConfigCallback

from maevit.data import VisionDataModule
from maevit.methods import BaseModule


class LogConfigCallback(SaveConfigCallback):
    """Save the resolved config next to the run and send it to every logger (e.g. W&B)."""

    def save_config(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        for logger in trainer.loggers:
            logger.log_hyperparams(self.config.as_dict())


class MAEViTCLI(LightningCLI):
    def add_arguments_to_parser(self, parser) -> None:
        parser.add_argument(
            "--test_after_fit", type=bool, default=False, help="Run `test` on the best checkpoint after `fit`."
        )

    def after_fit(self) -> None:
        if self.config.fit.test_after_fit:
            self.trainer.test(self.model, datamodule=self.datamodule, ckpt_path="best")


def main(args: list[str] | None = None) -> None:
    torch.set_float32_matmul_precision("high")
    MAEViTCLI(
        BaseModule,
        VisionDataModule,
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_callback=LogConfigCallback,
        save_config_kwargs={"overwrite": True},
        trainer_defaults={"accelerator": "auto", "devices": "auto", "precision": "16-mixed"},
        args=args,
    )


if __name__ == "__main__":
    main()
