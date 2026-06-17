import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, Precision, Recall, F1Score

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from src.config import Config
from src.utils.utils import get_device, set_seed, create_experiment_dir


class Trainer:
    def __init__(self, config: Config):
        """Initialize the trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        set_seed(config.training.seed)
        self.device = get_device(config.training.device)
        self.exp_dir = create_experiment_dir(
            config.logging.experiment_dir,
            config.logging.experiment_name
        )
        self.best_val_acc = 0.0
        self.metrics_history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []
        }
        
        self._setup_model()
        self._setup_criterion()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_metrics()

    def _setup_model(self) -> None:
        """Set up the model."""
        from src.models.model_factory import get_model
        self.model = get_model(self.config.model).to(self.device)

    def _setup_criterion(self) -> None:
        """Set up the loss criterion."""
        self.criterion = nn.CrossEntropyLoss()

    def _setup_optimizer(self) -> None:
        """Set up the optimizer."""
        opt_name = self.config.training.optimizer.lower()
        if opt_name == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        elif opt_name == "sgd":
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                momentum=0.9,
                weight_decay=self.config.training.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

    def _setup_scheduler(self) -> None:
        """Set up the learning rate scheduler."""
        sched_name = self.config.training.scheduler
        if sched_name is None:
            self.scheduler = None
        elif sched_name.lower() == "cosine":
            self.scheduler = lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs
            )
        elif sched_name.lower() == "step":
            self.scheduler = lr_scheduler.StepLR(
                self.optimizer,
                step_size=20,
                gamma=0.1
            )
        else:
            raise ValueError(f"Unknown scheduler: {sched_name}")

    def _setup_metrics(self) -> None:
        """Set up evaluation metrics."""
        num_classes = self.config.model.num_classes
        task = "multiclass"
        self.train_acc = Accuracy(task=task, num_classes=num_classes).to(self.device)
        self.val_acc = Accuracy(task=task, num_classes=num_classes).to(self.device)

    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float]:
        """Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        self.train_acc.reset()
        
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.training.epochs} [Train]")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            self.train_acc(outputs, labels)
            
            if batch_idx % self.config.logging.log_interval == 0:
                pbar.set_postfix({
                    "Loss": f"{loss.item():.4f}",
                    "Acc": f"{self.train_acc.compute():.4f}"
                })
        
        avg_loss = total_loss / len(train_loader)
        avg_acc = self.train_acc.compute().item()
        
        return avg_loss, avg_acc

    def _val_epoch(self, val_loader: DataLoader, epoch: int) -> Tuple[float, float]:
        """Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.eval()
        self.val_acc.reset()
        
        total_loss = 0.0
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{self.config.training.epochs} [Val]")
        
        with torch.no_grad():
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                self.val_acc(outputs, labels)
        
        avg_loss = total_loss / len(val_loader)
        avg_acc = self.val_acc.compute().item()
        
        return avg_loss, avg_acc

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save a model checkpoint.
        
        Args:
            epoch: Current epoch number
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "config": self.config,
        }
        
        if is_best:
            torch.save(checkpoint, os.path.join(self.exp_dir, "best_model.pth"))
        
        torch.save(checkpoint, os.path.join(self.exp_dir, "last_model.pth"))
        torch.save(self.metrics_history, os.path.join(self.exp_dir, "metrics_history.pth"))

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        """Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        print(f"Training on device: {self.device}")
        print(f"Experiment directory: {self.exp_dir}")
        
        for epoch in range(self.config.training.epochs):
            train_loss, train_acc = self._train_epoch(train_loader, epoch)
            val_loss, val_acc = self._val_epoch(val_loader, epoch)
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            self.metrics_history["train_loss"].append(train_loss)
            self.metrics_history["train_acc"].append(train_acc)
            self.metrics_history["val_loss"].append(val_loss)
            self.metrics_history["val_acc"].append(val_acc)
            
            print(f"Epoch {epoch+1}/{self.config.training.epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                print(f"New best validation accuracy: {self.best_val_acc:.4f}")
            
            if self.config.logging.save_checkpoint:
                if self.config.logging.save_best_only:
                    self._save_checkpoint(epoch, is_best=is_best)
                else:
                    self._save_checkpoint(epoch, is_best=is_best)

        print(f"Training complete! Best validation accuracy: {self.best_val_acc:.4f}")
