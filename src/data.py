"""CIFAR-10 splits and preprocessing.

CIFAR-10 fits in memory, so images stay as uint8 tensors and each batch is
augmented and resized at once. That is much faster than one image at a time.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]  # fmt: skip
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_split(data_dir: str, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = CIFAR10(data_dir, train=train, download=True)
    images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
    return images, torch.tensor(dataset.targets)


def make_loaders(config: dict) -> tuple[DataLoader, DataLoader]:
    """Return the training and validation loaders."""
    images, labels = load_split(config["data_dir"], train=True)
    generator = torch.Generator().manual_seed(config["seed"])
    order = torch.randperm(len(images), generator=generator)
    val, train = order[: config["val_size"]], order[config["val_size"] :]
    size = config["batch_size"]
    return (
        DataLoader(TensorDataset(images[train], labels[train]), size, shuffle=True),
        DataLoader(TensorDataset(images[val], labels[val]), size),
    )


def make_test_loader(config: dict) -> DataLoader:
    return DataLoader(
        TensorDataset(*load_split(config["data_dir"], train=False)), config["batch_size"]
    )


def augment(images: torch.Tensor, padding: int = 4) -> torch.Tensor:
    """Random horizontal flip and random shifted crop, chosen per image."""
    n, _, height, width = images.shape
    flip = torch.rand(n) < 0.5
    images = torch.where(flip.view(-1, 1, 1, 1), images.flip(-1), images)
    padded = F.pad(images.float(), [padding] * 4, mode="reflect")
    rows = torch.randint(0, 2 * padding + 1, (n, 1)) + torch.arange(height)
    cols = torch.randint(0, 2 * padding + 1, (n, 1)) + torch.arange(width)
    batch = torch.arange(n).view(-1, 1, 1)
    # Advanced indexing puts channels last, so move them back.
    return padded[batch, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


def preprocess(images: torch.Tensor, image_size: int) -> torch.Tensor:
    """Resize 0-255 images and normalise them like the ImageNet training data."""
    resized = F.interpolate(
        images.float() / 255, size=(image_size, image_size), mode="bilinear", align_corners=False
    )
    return (resized - MEAN) / STD
