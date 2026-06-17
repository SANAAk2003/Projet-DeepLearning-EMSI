import os
import time
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, Precision, Recall, F1Score
from torch.cuda.amp import GradScaler, autocast

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from src.utils.utils import set_seed, get_device, create_experiment_dir


class Part1ClassificationTrainer:
    """Enhanced classification trainer for Part I with all required features."""
    def __init__(
        self,
        model: nn.Module,
        config: Dict,
    ):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model
            config: Configuration dictionary
        """
        self.config = config
        self.device = get_device(config.get("device", "auto"))
        self.model = model.to(self.device)
        self.seed = config.get("seed", 42)
        
        # Training setup
        self.epochs = config.get("epochs", 50)
        self.grad_clip = config.get("grad_clip", None)
        self.use_mixed_precision = config.get("use_mixed_precision", False)
        
        # Early stopping
        self.patience = config.get("early_stopping_patience", 10)
        self.min_improvement = config.get("early_stopping_min_improvement", 1e-4)
        self.best_val_loss = float("inf")
        self.early_stopping_counter = 0
        
        # Optimizer and scheduler
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get("lr", 1e-3),
            weight_decay=config.get("weight_decay", 1e-4)
        )
        
        scheduler_type = config.get("scheduler", "cosine")
        if scheduler_type == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        elif scheduler_type == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, "min", patience=5)
        else:
            self.scheduler = None
            
        # Metrics
        task = "binary" if config.get("num_classes", 2) == 2 else "multiclass"
        num_classes = config.get("num_classes", 2)
        self.metrics = {
            "accuracy": Accuracy(task=task, num_classes=num_classes).to(self.device),
            "precision": Precision(task=task, num_classes=num_classes, average="weighted").to(self.device),
            "recall": Recall(task=task, num_classes=num_classes, average="weighted").to(self.device),
            "f1": F1Score(task=task, num_classes=num_classes, average="weighted").to(self.device)
        }
        
        # Checkpointing
        self.experiment_dir = create_experiment_dir(
            config.get("experiment_dir", "./experiments"),
            config.get("experiment_name", "part1_default")
        )
        self.best_model_path = os.path.join(self.experiment_dir, "best_model.pth")
        self.last_model_path = os.path.join(self.experiment_dir, "last_model.pth")
        
        # History
        self.history: Dict = {
            "train_loss": [], "train_acc": [], "train_f1": [],
            "val_loss": [], "val_acc": [], "val_f1": []
        }
        self.training_time = 0
        
        # Mixed precision
        self.scaler = GradScaler() if self.use_mixed_precision else None
        
        set_seed(self.seed)
        
    def _train_epoch(self, train_loader: DataLoader) -> Dict:
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        
        for metric in self.metrics.values():
            metric.reset()
            
        for batch in tqdm(train_loader, desc="Training"):
            X, y = batch
            X, y = X.to(self.device), y.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(X)
                    loss = self.criterion(outputs, y)
                    
                self.scaler.scale(loss).backward()
                
                if self.grad_clip:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
            else:
                outputs = self.model(X)
                loss = self.criterion(outputs, y)
                loss.backward()
                
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                self.optimizer.step()
                
            epoch_loss += loss.item() * X.size(0)
            
            preds = torch.argmax(outputs, dim=1)
            for metric in self.metrics.values():
                metric(preds, y)
                
        avg_loss = epoch_loss / len(train_loader.dataset)
        results = {
            "loss": avg_loss,
            "accuracy": self.metrics["accuracy"].compute().item(),
            "precision": self.metrics["precision"].compute().item(),
            "recall": self.metrics["recall"].compute().item(),
            "f1": self.metrics["f1"].compute().item()
        }
        
        return results
        
    def _val_epoch(self, val_loader: DataLoader) -> Dict:
        """Validate for one epoch."""
        self.model.eval()
        epoch_loss = 0.0
        
        for metric in self.metrics.values():
            metric.reset()
            
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                X, y = batch
                X, y = X.to(self.device), y.to(self.device)
                
                outputs = self.model(X)
                loss = self.criterion(outputs, y)
                
                epoch_loss += loss.item() * X.size(0)
                
                preds = torch.argmax(outputs, dim=1)
                for metric in self.metrics.values():
                    metric(preds, y)
                    
        avg_loss = epoch_loss / len(val_loader.dataset)
        results = {
            "loss": avg_loss,
            "accuracy": self.metrics["accuracy"].compute().item(),
            "precision": self.metrics["precision"].compute().item(),
            "recall": self.metrics["recall"].compute().item(),
            "f1": self.metrics["f1"].compute().item()
        }
        
        return results
        
    def _save_checkpoint(self, is_best: bool = False) -> None:
        """Save checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "config": self.config,
            "history": self.history,
            "best_val_loss": self.best_val_loss,
            "training_time": self.training_time
        }
        
        torch.save(checkpoint, self.last_model_path)
        if is_best:
            torch.save(checkpoint, self.best_model_path)
            
    def load_best_model(self) -> None:
        """Load best model from checkpoint."""
        if os.path.exists(self.best_model_path):
            checkpoint = torch.load(self.best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            
    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        """Train the model."""
        print(f"Training on {self.device}")
        print(f"Experiment directory: {self.experiment_dir}")
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch+1}/{self.epochs}")
            train_results = self._train_epoch(train_loader)
            val_results = self._val_epoch(val_loader)
            
            # Update history
            self.history["train_loss"].append(train_results["loss"])
            self.history["train_acc"].append(train_results["accuracy"])
            self.history["train_f1"].append(train_results["f1"])
            self.history["val_loss"].append(val_results["loss"])
            self.history["val_acc"].append(val_results["accuracy"])
            self.history["val_f1"].append(val_results["f1"])
            
            # Step scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_results["loss"])
                else:
                    self.scheduler.step()
                    
            # Print summary
            print(f"Train Loss: {train_results['loss']:.4f}, Train Acc: {train_results['accuracy']:.4f}, Train F1: {train_results['f1']:.4f}")
            print(f"Val Loss: {val_results['loss']:.4f}, Val Acc: {val_results['accuracy']:.4f}, Val F1: {val_results['f1']:.4f}")
            
            # Early stopping check
            improvement = self.best_val_loss - val_results["loss"]
            if improvement > self.min_improvement:
                print(f"New best validation loss: {val_results['loss']:.4f}")
                self.best_val_loss = val_results["loss"]
                self.early_stopping_counter = 0
                self._save_checkpoint(is_best=True)
            else:
                self.early_stopping_counter += 1
                print(f"Early stopping counter: {self.early_stopping_counter}/{self.patience}")
                
                if self.early_stopping_counter >= self.patience:
                    print("Early stopping triggered!")
                    break
                    
            self._save_checkpoint(is_best=False)
            
        self.training_time = time.time() - start_time
        print(f"\nTraining completed in {self.training_time:.2f} seconds")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        
    def evaluate(self, test_loader: DataLoader, load_best: bool = True) -> Dict:
        """Evaluate on test set."""
        if load_best:
            self.load_best_model()
            
        self.model.eval()
        test_results = self._val_epoch(test_loader)
        
        print("\n=== Test Results ===")
        for k, v in test_results.items():
            print(f"{k}: {v:.4f}")
            
        return test_results
