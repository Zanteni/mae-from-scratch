"""STL-10: 100k unlabeled images for pre-training, 5k/8k labeled train/test images (96x96).

Pre-training never sees a test image; classification holds out part of the
labeled train split for validation so `test` is touched only once, at the end.
"""

import torch
from torch.utils.data import Subset
from torchvision.datasets import STL10
from torchvision.transforms import InterpolationMode, v2

from maevit.data.base import VisionDataModule


class STL10Base(VisionDataModule):
    mean = (0.4467, 0.4398, 0.4066)
    std = (0.2603, 0.2566, 0.2713)
    image_size = 96

    def prepare_data(self) -> None:
        STL10(self.root, split="train", download=True)

    def eval_transform(self) -> v2.Transform:
        return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), self.normalize()])

    def train_transform(self, min_scale: float, randaugment_ops: int = 0) -> v2.Transform:
        """Random resized crop + flip; `randaugment_ops=0` disables RandAugment."""
        return v2.Compose([
            v2.ToImage(),
            v2.RandomResizedCrop(self.image_size, scale=(min_scale, 1.0), interpolation=InterpolationMode.BICUBIC),
            v2.RandomHorizontalFlip(),
            v2.RandAugment(num_ops=randaugment_ops),
            v2.ToDtype(torch.float32, scale=True),
            self.normalize(),
        ])


class STL10Pretrain(STL10Base):
    """Train on the 100k unlabeled images; validate reconstruction on the train split."""

    def setup(self, stage: str) -> None:
        self.train_set = STL10(self.root, split="unlabeled", transform=self.train_transform(min_scale=0.2))
        self.val_set = STL10(self.root, split="train", transform=self.eval_transform())


class STL10Classification(STL10Base):
    """Labeled train split -> (train, val) with a fixed seed; official test split for the final score.

    `label_fraction` keeps only part of the training labels, to measure label efficiency.
    """

    num_classes = 10

    def __init__(
        self,
        root: str = "data",
        batch_size: int = 256,
        num_workers: int = 4,
        label_fraction: float = 1.0,
        val_fraction: float = 0.1,
        min_scale: float = 0.2,
        randaugment_ops: int = 0,
        seed: int = 0,
    ):
        super().__init__(root, batch_size, num_workers)
        self.label_fraction = label_fraction
        self.val_fraction = val_fraction
        self.min_scale = min_scale
        self.randaugment_ops = randaugment_ops
        self.seed = seed

    def setup(self, stage: str) -> None:
        train_transform = self.train_transform(self.min_scale, self.randaugment_ops)
        augmented = STL10(self.root, split="train", transform=train_transform)
        plain = STL10(self.root, split="train", transform=self.eval_transform())

        order = torch.randperm(len(plain), generator=torch.Generator().manual_seed(self.seed)).tolist()
        n_val = int(len(order) * self.val_fraction)
        n_train = int((len(order) - n_val) * self.label_fraction)

        self.val_set = Subset(plain, order[:n_val])
        self.train_set = Subset(augmented, order[n_val : n_val + n_train])
        self.test_set = STL10(self.root, split="test", transform=self.eval_transform())
