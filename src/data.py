"""CIFAR-10 data pipeline: augmentation, deterministic split, loaders."""

import torch
import torchvision
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Augmentation is applied to the training split only. RandomErasing runs after
# normalization, so it erases to the normalized zero-mean value rather than black.
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.33)),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])


def get_loaders(data_dir="./data", batch_size=64, seed=42):
    """Build train / val / test loaders.

    The 50k training set is split 45k/5k with a fixed seed so that every
    experiment sees exactly the same validation set. The validation subset is
    drawn from a copy of the dataset carrying eval_transform, so no augmentation
    leaks into validation.
    """
    train_full = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform)
    val_full = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=eval_transform)
    test_data = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform)

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(range(50_000), [45_000, 5_000],
                                              generator=generator)

    train_data = torch.utils.data.Subset(train_full, train_indices)
    val_data = torch.utils.data.Subset(val_full, val_indices)

    return (
        DataLoader(train_data, batch_size=batch_size, shuffle=True),
        DataLoader(val_data, batch_size=batch_size, shuffle=False),
        DataLoader(test_data, batch_size=batch_size, shuffle=False),
    )
