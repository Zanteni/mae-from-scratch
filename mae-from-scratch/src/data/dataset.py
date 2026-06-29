import torch
from torch.utils.data import DataLoader, ConcatDataset
import torchvision.datasets as datasets
import torchvision.transforms as transforms


def get_dataloader(
    root: str       = "./data",
    batch_size: int = 64,
    num_workers: int = 2,
    img_size: int   = 224,
):
    """
    MAE dataloader for Oxford Flowers102.
    All three splits (train/val/test) are combined since
    MAE is self-supervised and requires no labels.
    """

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        # No normalization — MAE loss normalizes per patch internally
    ])

    train_set = datasets.Flowers102(root=root, split="train", download=True, transform=transform)
    val_set   = datasets.Flowers102(root=root, split="val",   download=True, transform=transform)
    test_set  = datasets.Flowers102(root=root, split="test",  download=True, transform=transform)

    dataset = ConcatDataset([train_set, val_set, test_set])

    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
    )

    print(f"Dataset size : {len(dataset)} images")
    print(f"Steps/epoch  : {len(loader)}")

    return loader