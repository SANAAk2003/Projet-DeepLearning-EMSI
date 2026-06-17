import torch

from src.config import Config
from src.data.dataset_manager import DatasetManager
from src.utils.trainer import Trainer
from src.utils.visualization import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_sample_predictions
)


def main():
    """Main training function."""
    config = Config()
    
    dataset_manager = DatasetManager(config.data)
    train_loader, val_loader, test_loader = dataset_manager.get_dataloaders(
        val_ratio=0.1,
        seed=config.training.seed
    )
    
    trainer = Trainer(config)
    trainer.train(train_loader, val_loader)
    
    print("Generating visualizations...")
    plot_training_curves(trainer.metrics_history, trainer.exp_dir)
    plot_confusion_matrix(trainer.model, test_loader, config, trainer.exp_dir)
    plot_sample_predictions(trainer.model, test_loader, config, trainer.exp_dir)
    print(f"Visualizations saved to {trainer.exp_dir}")


if __name__ == "__main__":
    main()
