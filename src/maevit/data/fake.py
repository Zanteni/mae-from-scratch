"""Random images: smoke-test any config on any machine without downloading data."""

import torch
from torchvision.datasets import FakeData
from torchvision.transforms import v2

from maevit.data.base import VisionDataModule


class FakeDataModule(VisionDataModule):
    def __init__(
        self,
        image_size: int = 32,
        num_classes: int = 10,
        size: int = 64,
        batch_size: int = 16,
        num_workers: int = 0,
    ):
        super().__init__(root="", batch_size=batch_size, num_workers=num_workers)
        self.image_size = image_size
        self.num_classes = num_classes
        self.size = size

    def setup(self, stage: str) -> None:
        transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), self.normalize()])
        self.train_set, self.val_set, self.test_set = (
            FakeData(
                self.size, (3, self.image_size, self.image_size), self.num_classes, transform,
                random_offset=split * self.size,
            )
            for split in range(3)
        )
