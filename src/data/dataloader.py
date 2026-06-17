from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.config import DataConfig


def get_transforms(config: DataConfig, is_train: bool) -> transforms.Compose:
    """Get data transforms for training or validation.
    
    Args:
        config: Data configuration
        is_train: Whether to return training transforms
    
    Returns:
        Compose object containing the transforms
    """
    transform_list = []
    
    if is_train:
        transform_list.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(config.normalize_mean, config.normalize_std),
    ])
    
    return transforms.Compose(transform_list)


def get_dataset(config: DataConfig, is_train: bool) -> Dataset:
    """Get the dataset (CIFAR-10 or CIFAR-100).
    
    Args:
        config: Data configuration
        is_train: Whether to return training or test dataset
    
    Returns:
        PyTorch Dataset object
    """
    transform = get_transforms(config, is_train)
    
    if config.dataset_name.lower() == "cifar10":
        return datasets.CIFAR10(
            root=config.data_dir,
            train=is_train,
            download=True,
            transform=transform,
        )
    elif config.dataset_name.lower() == "cifar100":
        return datasets.CIFAR100(
            root=config.data_dir,
            train=is_train,
            download=True,
            transform=transform,
        )
    else:
        raise ValueError(f"Unknown dataset: {config.dataset_name}")


def get_dataloaders(config: DataConfig) -> Tuple[DataLoader, DataLoader]:
    """Get train and validation dataloaders.
    
    Args:
        config: Data configuration
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = get_dataset(config, is_train=True)
    val_dataset = get_dataset(config, is_train=False)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )
    
    return train_loader, val_loader


def get_class_names(dataset_name: str) -> Dict[int, str]:
    """Get class names for the dataset.
    
    Args:
        dataset_name: Name of the dataset ('cifar10' or 'cifar100')
    
    Returns:
        Dictionary mapping class index to class name
    """
    if dataset_name.lower() == "cifar10":
        return {
            0: "airplane", 1: "automobile", 2: "bird", 3: "cat", 4: "deer",
            5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck",
        }
    elif dataset_name.lower() == "cifar100":
        return datasets.CIFAR100.classes
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
