import os
from typing import Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


class FashionMNISTManager:
    """Data manager for FashionMNIST dataset."""
    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 128,
        num_workers: int = 0,
        pin_memory: bool = True,
        download: bool = True
    ):
        """
        Initialize FashionMNISTManager.
        
        Args:
            data_dir: Directory to store dataset
            batch_size: Batch size for dataloaders
            num_workers: Number of data loading workers
            pin_memory: Pin memory for GPU
            download: Whether to download the dataset
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.download = download
        
        self.class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        
        self.datasets = None
        self.dataloaders = None
        
    def load_data(self) -> None:
        """Load and prepare FashionMNIST datasets."""
        self.datasets = {
            "train": datasets.FashionMNIST(
                root=self.data_dir, train=True, download=self.download, transform=self.transform
            ),
            "val": datasets.FashionMNIST(
                root=self.data_dir, train=True, download=self.download, transform=self.transform
            ),
            "test": datasets.FashionMNIST(
                root=self.data_dir, train=False, download=self.download, transform=self.transform
            )
        }
        
        # Split train into train/val
        train_size = int(0.9 * len(self.datasets["train"]))
        val_size = len(self.datasets["train"]) - train_size
        self.datasets["train"], self.datasets["val"] = torch.utils.data.random_split(
            self.datasets["train"], [train_size, val_size]
        )
        
    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get train/val/test dataloaders."""
        if not self.datasets:
            self.load_data()
            
        dataloaders = {}
        for split, dataset in self.datasets.items():
            shuffle = (split == "train")
            dataloaders[split] = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory
            )
            
        return dataloaders["train"], dataloaders["val"], dataloaders["test"]
