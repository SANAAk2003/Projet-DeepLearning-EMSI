import os
from typing import Tuple, Dict
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader


class TabularDataset(Dataset):
    """PyTorch Dataset for tabular data."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class TabularDataManager:
    """Comprehensive data manager for tabular classification tasks."""
    def __init__(
        self,
        dataset_name: str = "breast_cancer",
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ):
        """
        Initialize the data manager.
        
        Args:
            dataset_name: Name of the dataset
            test_size: Proportion of test data
            val_size: Proportion of validation data (from training split)
            random_state: Random seed
        """
        self.dataset_name = dataset_name
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.feature_names = []
        self.class_names = []
        self.datasets: Dict[str, TabularDataset] = {}
        
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess the dataset.
        
        Returns:
            Tuple of (X, y)
        """
        if self.dataset_name == "breast_cancer":
            data = load_breast_cancer()
            X = data.data
            y = data.target
            self.feature_names = data.feature_names.tolist()
            self.class_names = data.target_names.tolist()
        else:
            raise ValueError(f"Dataset {self.dataset_name} not supported")
        
        # Check for missing values
        if np.isnan(X).any():
            # Impute with mean
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy="mean")
            X = imputer.fit_transform(X)
            
        return X, y
    
    def preprocess(self) -> None:
        """
        Preprocess the data: split, normalize, create PyTorch datasets.
        """
        X, y = self.load_data()
        
        # Split into train/test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        # Split train into train/val
        val_size_adj = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_size_adj, random_state=self.random_state, stratify=y_train_val
        )
        
        # Normalize
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        
        # Create PyTorch datasets
        self.datasets = {
            "train": TabularDataset(X_train, y_train),
            "val": TabularDataset(X_val, y_val),
            "test": TabularDataset(X_test, y_test)
        }
        
    def get_dataloaders(
        self,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = True
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Get train/val/test dataloaders.
        
        Args:
            batch_size: Batch size
            num_workers: Number of data loading workers
            pin_memory: Pin memory for GPU
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        if not self.datasets:
            self.preprocess()
            
        dataloaders = {}
        for split, dataset in self.datasets.items():
            dataloaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=num_workers,
                pin_memory=pin_memory
            )
            
        return dataloaders["train"], dataloaders["val"], dataloaders["test"]
