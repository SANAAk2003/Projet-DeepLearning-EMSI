import torch
import torch.nn as nn
import torch.optim as optim

from src.data.imdb_dataset_manager import IMDBDatasetManager
from src.models.rnn.classifiers import RNNClassifier
from src.trainers.classification_trainer import ClassificationTrainer


def main():
    # Configuration
    config = {
        "dataset": {
            "min_freq": 2,
            "max_seq_len": 256,
            "max_samples": 5000  # Small for quick testing, remove for full dataset
        },
        "model": {
            "embed_dim": 256,
            "hidden_size": 512,
            "cell_type": "pytorch_lstm",  # manual_rnn, manual_lstm, manual_gru, pytorch_*
            "num_classes": 2,
            "dropout": 0.5,
            "bidirectional": False
        },
        "training": {
            "batch_size": 32,
            "epochs": 5,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "seed": 42,
            "device": "auto"
        },
        "logging": {
            "experiment_dir": "./experiments",
            "experiment_name": "imdb_lstm"
        }
    }
    
    # Load dataset
    print("Loading dataset...")
    data_manager = IMDBDatasetManager(**config["dataset"])
    data_manager.load_and_preprocess()
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(
        batch_size=config["training"]["batch_size"]
    )
    print(f"Vocab size: {len(data_manager.vocab)}")
    
    # Initialize model
    print("Initializing model...")
    model = RNNClassifier(
        vocab_size=len(data_manager.vocab),
        **config["model"]
    )
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Initialize trainer
    trainer_config = {**config["training"], **config["logging"], "num_classes": config["model"]["num_classes"]}
    trainer = ClassificationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=trainer_config
    )
    
    # Train
    print("Starting training...")
    trainer.train(train_loader, val_loader)
    
    # Evaluate on test set (simplified)
    print("Evaluating on test set...")
    # (You could add test evaluation here)


if __name__ == "__main__":
    main()
