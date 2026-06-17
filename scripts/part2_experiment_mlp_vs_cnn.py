import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report

from src.data.fashion_mnist_manager import FashionMNISTManager
from src.models.mlp import FashionMLP
from src.models.cnn import LeNet, ImprovedLeNet
from src.trainers import Part1ClassificationTrainer
from src.utils import (
    count_parameters,
    plot_training_history,
    plot_confusion_matrix,
    plot_roc_curve,
    get_predictions,
    generate_comparison_table,
    plot_model_comparison,
    visualize_kernels,
    visualize_feature_maps
)


def run_single_model(
    model: nn.Module,
    model_name: str,
    config: dict,
    data_manager: FashionMNISTManager
) -> dict:
    """
    Train and evaluate a single model.
    
    Args:
        model: PyTorch model
        model_name: Name of the model
        config: Configuration dict
        data_manager: FashionMNISTManager
        
    Returns:
        Dictionary of results
    """
    print(f"\n{'='*50}")
    print(f"Training model: {model_name}")
    print(f"{'='*50}\n")
    
    # Get data
    train_loader, val_loader, test_loader = data_manager.get_dataloaders()
    
    # Create trainer
    trainer_config = config.copy()
    trainer_config["experiment_name"] = f"part2_{model_name}"
    trainer = Part1ClassificationTrainer(model, trainer_config)
    
    # Train
    start_time = time.time()
    trainer.train(train_loader, val_loader)
    training_time = time.time() - start_time
    
    # Evaluate
    test_results = trainer.evaluate(test_loader)
    
    # Get predictions for visualizations
    y_true, y_pred, y_score = get_predictions(model, test_loader, trainer.device)
    
    # Plot training history
    plot_training_history(trainer.history, "figures/part2", prefix=f"{model_name}_")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, data_manager.class_names, "figures/part2", prefix=f"{model_name}_")
    
    # Visualize kernels and feature maps if it's a CNN
    if hasattr(model, "conv1"):
        visualize_kernels(model, "conv1", "figures/part2", prefix=f"{model_name}_")
        # Get a sample input
        sample_input, _ = next(iter(test_loader))
        sample_input = sample_input[:1].to(trainer.device)
        visualize_feature_maps(
            model,
            sample_input,
            ["conv1"],
            "figures/part2",
            prefix=f"{model_name}_"
        )
    
    # Count parameters
    num_params = count_parameters(model)
    
    # Collect results
    result = {
        "Model": model_name,
        "Accuracy": test_results["accuracy"],
        "Precision": test_results["precision"],
        "Recall": test_results["recall"],
        "F1": test_results["f1"],
        "Val Loss": trainer.best_val_loss,
        "Training Time (s)": training_time,
        "Parameters": num_params
    }
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=data_manager.class_names))
    
    return result


def main():
    # Configuration
    config = {
        "training": {
            "batch_size": 128,
            "epochs": 10,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "use_mixed_precision": False,
            "grad_clip": 1.0,
            "early_stopping_patience": 5,
            "scheduler": "cosine",
            "seed": 42,
            "device": "auto",
            "num_classes": 10
        },
        "logging": {
            "experiment_dir": "./experiments"
        }
    }
    
    # Load data
    print("Loading FashionMNIST...")
    data_manager = FashionMNISTManager(batch_size=config["training"]["batch_size"])
    data_manager.load_data()
    print("Data loaded!\n")
    
    # Compare manual ops with PyTorch
    from src.models.cnn import compare_manual_and_pytorch
    compare_manual_and_pytorch()
    
    # Create models
    models = [
        ("MLP", FashionMLP(input_size=784, hidden_sizes=[512, 256])),
        ("LeNet", LeNet(num_classes=10)),
        ("ImprovedLeNet", ImprovedLeNet(num_classes=10))
    ]
    
    # Run experiments
    all_results = []
    for name, model in models:
        result = run_single_model(model, name, config, data_manager)
        all_results.append(result)
        
    # Create comparison
    results_df = pd.DataFrame(all_results)
    generate_comparison_table(results_df, "figures/part2", "part2_mlp_cnn_comparison")
    plot_model_comparison(results_df, "figures/part2")
    
    print("\n" + "="*50)
    print("All experiments complete! Results saved in figures/part2/")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()
