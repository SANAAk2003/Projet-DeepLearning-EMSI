import os
import hashlib
import requests
from typing import Dict, Tuple, Optional
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms
import torch

try:
    from tqdm import tqdm
except ImportError:
    # Fallback for when tqdm is not available
    def tqdm(iterable, *args, **kwargs):
        return iterable

from src.config import DataConfig
from src.utils.utils import get_device


class DatasetManager:
    """Comprehensive dataset manager with caching, validation, and DataLoader creation."""

    def __init__(self, config: DataConfig):
        """Initialize the Dataset Manager.
        
        Args:
            config: Data configuration
        """
        self.config = config
        self.device = get_device()
        self._ensure_data_dir()
        self.datasets: Dict[str, Dataset] = {}

    def _ensure_data_dir(self) -> None:
        """Create data directory if it doesn't exist."""
        os.makedirs(self.config.data_dir, exist_ok=True)

    @staticmethod
    def _compute_hash(file_path: str, hash_type: str = "sha256") -> str:
        """Compute hash of a file for integrity validation.
        
        Args:
            file_path: Path to file
            hash_type: Hash algorithm (sha256 or md5)
        
        Returns:
            Hexadecimal hash string
        """
        hash_func = hashlib.new(hash_type)
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_func.update(chunk)
        return hash_func.hexdigest()

    @staticmethod
    def _download_file(url: str, dest_path: str) -> None:
        """Download a file with progress display.
        
        Args:
            url: URL to download from
            dest_path: Destination path
        """
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        try:
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get("content-length", 0))
            block_size = 8192
            
            with open(dest_path, "wb") as f, tqdm(
                desc=f"Downloading {os.path.basename(dest_path)}",
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024
            ) as bar:
                for chunk in response.iter_content(chunk_size=block_size):
                    size = f.write(chunk)
                    bar.update(size)
                    
        except requests.RequestException as e:
            if os.path.exists(dest_path):
                os.remove(dest_path)
            raise RuntimeError(f"Failed to download {url}: {e}")

    def load_dataset(self, split: str = "train") -> Dataset:
        """Load or download a dataset.
        
        Args:
            split: Dataset split ("train" or "test")
        
        Returns:
            PyTorch Dataset
        """
        if split in self.datasets:
            return self.datasets[split]

        transform = self._get_transforms(split == "train")
        
        if self.config.dataset_name.lower() == "cifar10":
            dataset = datasets.CIFAR10(
                root=self.config.data_dir,
                train=(split == "train"),
                download=True,
                transform=transform
            )
        elif self.config.dataset_name.lower() == "cifar100":
            dataset = datasets.CIFAR100(
                root=self.config.data_dir,
                train=(split == "train"),
                download=True,
                transform=transform
            )
        else:
            raise ValueError(f"Unsupported dataset: {self.config.dataset_name}")
        
        self.datasets[split] = dataset
        return dataset

    def _get_transforms(self, is_train: bool) -> transforms.Compose:
        """Get data transforms.
        
        Args:
            is_train: Whether to get training transforms
        
        Returns:
            Transform compose
        """
        transform_list = []
        
        if is_train:
            transform_list.extend([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip()
            ])
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(self.config.normalize_mean, self.config.normalize_std)
        ])
        
        return transforms.Compose(transform_list)

    def split_dataset(
        self,
        dataset: Dataset,
        val_ratio: float = 0.1,
        test_ratio: float = 0.0,
        seed: Optional[int] = None
    ) -> Tuple[Dataset, Dataset, Dataset]:
        """Split dataset into train/val/test.
        
        Args:
            dataset: Dataset to split
            val_ratio: Ratio of validation data
            test_ratio: Ratio of test data
            seed: Random seed
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        total_size = len(dataset)
        val_size = int(total_size * val_ratio)
        test_size = int(total_size * test_ratio)
        train_size = total_size - val_size - test_size
        
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
        else:
            generator = None
        
        splits = random_split(
            dataset,
            [train_size, val_size, test_size],
            generator=generator
        )
        
        return splits[0], splits[1], splits[2]

    def create_dataloader(
        self,
        dataset: Dataset,
        batch_size: Optional[int] = None,
        shuffle: bool = True,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None
    ) -> DataLoader:
        """Create PyTorch DataLoader with GPU optimizations.
        
        Args:
            dataset: Dataset
            batch_size: Batch size (defaults to config)
            shuffle: Whether to shuffle
            num_workers: Number of workers (defaults to config)
            pin_memory: Pin memory (defaults to config)
        
        Returns:
            PyTorch DataLoader
        """
        return DataLoader(
            dataset,
            batch_size=batch_size or self.config.batch_size,
            shuffle=shuffle,
            num_workers=num_workers or self.config.num_workers,
            pin_memory=pin_memory if pin_memory is not None else self.config.pin_memory,
            persistent_workers=(num_workers or self.config.num_workers) > 0
        )

    def get_dataloaders(
        self,
        val_ratio: float = 0.1,
        test_ratio: float = 0.0,
        seed: Optional[int] = None
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get train/val/test dataloaders.
        
        Args:
            val_ratio: Validation ratio
            test_ratio: Test ratio
            seed: Random seed
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        train_dataset = self.load_dataset("train")
        test_dataset = self.load_dataset("test")
        
        if val_ratio > 0.0:
            train_dataset, val_dataset, _ = self.split_dataset(
                train_dataset, val_ratio, 0.0, seed
            )
        else:
            val_dataset = test_dataset
        
        train_loader = self.create_dataloader(train_dataset, shuffle=True)
        val_loader = self.create_dataloader(val_dataset, shuffle=False)
        test_loader = self.create_dataloader(test_dataset, shuffle=False)
        
        return train_loader, val_loader, test_loader

    @staticmethod
    def get_class_names(dataset_name: str) -> Dict[int, str]:
        """Get class names for dataset.
        
        Args:
            dataset_name: Name of dataset
        
        Returns:
            Dictionary mapping class index to name
        """
        if dataset_name.lower() == "cifar10":
            return {
                0: "airplane", 1: "automobile", 2: "bird", 3: "cat", 4: "deer",
                5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck"
            }
        elif dataset_name.lower() == "cifar100":
            return datasets.CIFAR100.classes
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
