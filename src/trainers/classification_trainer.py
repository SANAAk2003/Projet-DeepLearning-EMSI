import os
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, Precision, Recall, F1Score

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from src.utils.utils import set_seed, get_device, create_experiment_dir


class ClassificationTrainer:
    """Trainer for classification tasks (e.g., IMDb sentiment)."""
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        config: Dict,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        vocab: Optional[object] = None
    ):
        """Initialize Classification Trainer.
        
        Args:
            model: PyTorch model to train
            criterion: Loss function
            optimizer: Optimizer
            config: Configuration dictionary
            scheduler: Learning rate scheduler (optional)
        """
        self.config = config
        self.device = get_device(config.get("device", "auto"))
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.vocab = vocab
        
        # Training setup
        self.epochs = config.get("epochs", 10)
        self.grad_clip = config.get("grad_clip", None)
        self.seed = config.get("seed", 42)
        
        # Metrics
        self.num_classes = config.get("num_classes", 2)
        task = "binary" if self.num_classes == 2 else "multiclass"
        self.train_acc = Accuracy(task=task, num_classes=self.num_classes).to(self.device)
        self.val_acc = Accuracy(task=task, num_classes=self.num_classes).to(self.device)
        self.train_precision = Precision(task=task, num_classes=self.num_classes, average="weighted").to(self.device)
        self.val_precision = Precision(task=task, num_classes=self.num_classes, average="weighted").to(self.device)
        self.train_recall = Recall(task=task, num_classes=self.num_classes, average="weighted").to(self.device)
        self.val_recall = Recall(task=task, num_classes=self.num_classes, average="weighted").to(self.device)
        self.train_f1 = F1Score(task=task, num_classes=self.num_classes, average="weighted").to(self.device)
        self.val_f1 = F1Score(task=task, num_classes=self.num_classes, average="weighted").to(self.device)
        
        # Checkpointing
        self.experiment_dir = create_experiment_dir(
            config.get("experiment_dir", "./experiments"),
            config.get("experiment_name", "classification")
        )
        self.best_val_acc = 0.0
        
        # History
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], "train_f1": [],
            "val_loss": [], "val_acc": [], "val_f1": []
        }
        
        set_seed(self.seed)
        
    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float, float]:
        """Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Tuple of (avg_loss, avg_acc, avg_f1)
        """
        self.model.train()
        self.train_acc.reset()
        self.train_precision.reset()
        self.train_recall.reset()
        self.train_f1.reset()
        
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")
        
        for texts, lengths, labels in pbar:
            texts = texts.to(self.device)
            lengths = lengths.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(texts, lengths)
            loss = self.criterion(logits, labels)
            loss.backward()
            
            # Gradient clipping
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
            self.optimizer.step()
            
            # Update metrics
            preds = torch.argmax(logits, dim=1)
            self.train_acc(preds, labels)
            self.train_precision(preds, labels)
            self.train_recall(preds, labels)
            self.train_f1(preds, labels)
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{self.train_acc.compute():.4f}"
            })
            
        if self.scheduler is not None:
            self.scheduler.step()
            
        avg_loss = total_loss / len(train_loader)
        avg_acc = self.train_acc.compute().item()
        avg_f1 = self.train_f1.compute().item()
        
        return avg_loss, avg_acc, avg_f1
    
    def _val_epoch(self, val_loader: DataLoader, epoch: int) -> Tuple[float, float, float]:
        """Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Tuple of (avg_loss, avg_acc, avg_f1)
        """
        self.model.eval()
        self.val_acc.reset()
        self.val_precision.reset()
        self.val_recall.reset()
        self.val_f1.reset()
        
        total_loss = 0.0
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Val]")
        
        with torch.no_grad():
            for texts, lengths, labels in pbar:
                texts = texts.to(self.device)
                lengths = lengths.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(texts, lengths)
                loss = self.criterion(logits, labels)
                
                # Update metrics
                preds = torch.argmax(logits, dim=1)
                self.val_acc(preds, labels)
                self.val_precision(preds, labels)
                self.val_recall(preds, labels)
                self.val_f1(preds, labels)
                total_loss += loss.item()
                
                # Update progress bar
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{self.val_acc.compute():.4f}"
                })
                
        avg_loss = total_loss / len(val_loader)
        avg_acc = self.val_acc.compute().item()
        avg_f1 = self.val_f1.compute().item()
        
        return avg_loss, avg_acc, avg_f1
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint.
        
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
            "vocab": self.vocab
        }
        
        if is_best:
            torch.save(checkpoint, os.path.join(self.experiment_dir, "best_model.pth"))
        torch.save(checkpoint, os.path.join(self.experiment_dir, "last_model.pth"))
        torch.save(self.history, os.path.join(self.experiment_dir, "history.pth"))
        
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        """Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        print(f"Training on: {self.device}")
        print(f"Experiment directory: {self.experiment_dir}")
        
        for epoch in range(self.epochs):
            train_loss, train_acc, train_f1 = self._train_epoch(train_loader, epoch)
            val_loss, val_acc, val_f1 = self._val_epoch(val_loader, epoch)
            
            # Update history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["train_f1"].append(train_f1)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)
            
            # Print summary
            print(f"Epoch {epoch+1}/{self.epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Check if best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                print(f"New best validation accuracy: {self.best_val_acc:.4f}")
                
            # Save checkpoint
            self._save_checkpoint(epoch, is_best)
            
        print(f"Training complete! Best validation accuracy: {self.best_val_acc:.4f}")
