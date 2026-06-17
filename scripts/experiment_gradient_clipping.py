import time
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any

from src.data.imdb_dataset_manager import IMDBDatasetManager
from src.models.rnn.classifiers import RNNClassifier
from src.trainers.classification_trainer import ClassificationTrainer
from src.utils.visualization import (
    count_parameters,
    plot_training_history,
    plot_gradient_clipping_comparison
)


def train_with_clip_setting(
    use_clip: bool,
    config: Dict[str, Any],
    data_manager: IMDBDatasetManager,
    device: torch.device
) -> Dict[str, Any]:
    """Train with or without gradient clipping and return history.
    
    Args:
        use_clip: Whether to use gradient clipping
        config: Configuration dictionary
        data_manager: IMDBDatasetManager
        device: Torch device
        
    Returns:
        Training history
    """
    clip_name = "with_clip" if use_clip else "without_clip"
    print(f"\n=== Training {clip_name.replace('_', ' ')} ===")
    
    # Initialize model
    model = RNNClassifier(
        vocab_size=len(data_manager.vocab),
        **config["model"]
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Initialize trainer
    trainer_config = {
        **config["training"],
        **config["logging"],
        "num_classes": config["model"]["num_classes"],
        "experiment_name": f"imdb_{clip_name}",
        "grad_clip": 1.0 if use_clip else None
    }
    trainer = ClassificationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=trainer_config,
        vocab=data_manager.vocab
    )
    
    # Train
    train_loader, val_loader, _ = data_manager.get_dataloaders(batch_size=config["training"]["batch_size"])
    trainer.train(train_loader, val_loader)
    
    # Plot training history
    plot_training_history(trainer.history, "figures/part3", prefix=f"{clip_name}_")
    
    return trainer.history


def main():
    # Configuration
    config = {
        "dataset": {
            "min_freq": 2,
            "max_seq_len": 256,
            "max_samples": 5000  # Small for testing
        },
        "model": {
            "embed_dim": 128,
            "hidden_size": 256,
            "cell_type": "pytorch_lstm",
            "num_classes": 2,
            "dropout": 0.5,
            "bidirectional": False
        },
        "training": {
            "batch_size": 32,
            "epochs": 3,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "seed": 42,
            "device": "auto"
        },
        "logging": {
            "experiment_dir": "./experiments",
            "experiment_name": "imdb_grad_clip"
        }
    }
    
    # Load dataset
    print("Loading dataset...")
    data_manager = IMDBDatasetManager(**config["dataset"])
    data_manager.load_and_preprocess()
    
    # Get device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Train both settings
    history_with_clip = train_with_clip_setting(True, config, data_manager, device)
    history_without_clip = train_with_clip_setting(False, config, data_manager, device)
    
    # Plot comparison
    plot_gradient_clipping_comparison(history_with_clip, history_without_clip, "figures/part3")
    
    print("\n=== Experiment Complete! ===")
    print("Results saved to figures/part3/")


if __name__ == "__main__":
    main()
