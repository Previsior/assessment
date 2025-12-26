from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass
class CIFAR10Loaders:
    train: DataLoader
    test: DataLoader


def cifar10_transforms_train() -> transforms.Compose:
    # Normalize to [-1, 1] by Normalize(mean=0.5, std=0.5) after ToTensor()
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def cifar10_transforms_test() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_cifar10_loaders(
    data_dir: str,
    batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = True,
) -> CIFAR10Loaders:
    train_set = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=cifar10_transforms_train(),
    )
    test_set = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=cifar10_transforms_test(),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=persistent_workers and num_workers > 0,
    )
    return CIFAR10Loaders(train=train_loader, test=test_loader)


@torch.no_grad()
def denorm_to_01(x: torch.Tensor) -> torch.Tensor:
    """
    x: in [-1, 1]
    return: in [0, 1]
    """
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
