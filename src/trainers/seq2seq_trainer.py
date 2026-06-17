import os
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchmetrics import Perplexity

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from src.utils.utils import set_seed, get_device, create_experiment_dir


class Seq2SeqTrainer:
    """Trainer for Seq2Seq tasks (e.g., translation)."""
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        config: Dict,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        src_vocab: Optional[object] = None,
        trg_vocab: Optional[object] = None
    ):
        """Initialize Seq2Seq Trainer.
        
        Args:
            model: PyTorch Seq2Seq model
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
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab
        
        # Training setup
        self.epochs = config.get("epochs", 10)
        self.grad_clip = config.get("grad_clip", None)
        self.seed = config.get("seed", 42)
        self.pad_idx = config.get("pad_idx", 0)
        
        # Metrics
        self.perplexity = Perplexity(ignore_index=self.pad_idx).to(self.device)
        
        # Checkpointing
        self.experiment_dir = create_experiment_dir(
            config.get("experiment_dir", "./experiments"),
            config.get("experiment_name", "seq2seq")
        )
        self.best_val_loss = float("inf")
        
        # History
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_ppl": [],
            "val_loss": [], "val_ppl": []
        }
        
        set_seed(self.seed)
        
    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[float, float]:
        """Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Tuple of (avg_loss, avg_ppl)
        """
        self.model.train()
        self.perplexity.reset()
        
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")
        
        for src, src_lengths, trg, trg_lengths in pbar:
            src = src.to(self.device)
            trg = trg.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(src, src_lengths, trg)
            
            # Compute loss (trg has sos, we predict from token 1)
            output_dim = outputs.shape[-1]
            outputs = outputs[:, 1:].reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)
            
            loss = self.criterion(outputs, trg)
            loss.backward()
            
            # Gradient clipping
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
            self.optimizer.step()
            
            # Update metrics
            self.perplexity(outputs, trg)
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "ppl": f"{torch.exp(torch.tensor(loss.item())):.4f}"
            })
            
        if self.scheduler is not None:
            self.scheduler.step()
            
        avg_loss = total_loss / len(train_loader)
        avg_ppl = self.perplexity.compute().item()
        
        return avg_loss, avg_ppl
    
    def _val_epoch(self, val_loader: DataLoader, epoch: int) -> Tuple[float, float]:
        """Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Tuple of (avg_loss, avg_ppl)
        """
        self.model.eval()
        self.perplexity.reset()
        
        total_loss = 0.0
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{self.epochs} [Val]")
        
        with torch.no_grad():
            for src, src_lengths, trg, trg_lengths in pbar:
                src = src.to(self.device)
                trg = trg.to(self.device)
                
                outputs = self.model(src, src_lengths, trg)
                
                # Compute loss
                output_dim = outputs.shape[-1]
                outputs = outputs[:, 1:].reshape(-1, output_dim)
                trg = trg[:, 1:].reshape(-1)
                
                loss = self.criterion(outputs, trg)
                
                # Update metrics
                self.perplexity(outputs, trg)
                total_loss += loss.item()
                
                # Update progress bar
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "ppl": f"{torch.exp(torch.tensor(loss.item())):.4f}"
                })
                
        avg_loss = total_loss / len(val_loader)
        avg_ppl = self.perplexity.compute().item()
        
        return avg_loss, avg_ppl
    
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
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "src_vocab": self.src_vocab,
            "trg_vocab": self.trg_vocab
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
            train_loss, train_ppl = self._train_epoch(train_loader, epoch)
            val_loss, val_ppl = self._val_epoch(val_loader, epoch)
            
            # Update history
            self.history["train_loss"].append(train_loss)
            self.history["train_ppl"].append(train_ppl)
            self.history["val_loss"].append(val_loss)
            self.history["val_ppl"].append(val_ppl)
            
            # Print summary
            print(f"Epoch {epoch+1}/{self.epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train PPL: {train_ppl:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Val PPL: {val_ppl:.4f}")
            
            # Check if best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                print(f"New best validation loss: {self.best_val_loss:.4f}")
                
            # Save checkpoint
            self._save_checkpoint(epoch, is_best)
            
        print(f"Training complete! Best validation loss: {self.best_val_loss:.4f}")
