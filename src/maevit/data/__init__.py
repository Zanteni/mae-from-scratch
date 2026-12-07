from maevit.data.base import VisionDataModule
from maevit.data.fake import FakeDataModule
from maevit.data.stl10 import STL10Classification, STL10Pretrain

__all__ = ["FakeDataModule", "STL10Classification", "STL10Pretrain", "VisionDataModule"]
