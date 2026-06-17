import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch
from sklearn.metrics import classification_report

from src.data.tabular import TabularDataManager
from src.models.mlp import SequentialMLP, CustomMLP
from src.trainers import Part1ClassificationTrainer
from src.utils import (
    inspect_parameters,
    initialize_weights,
    plot_training_history,
    plot_confusion_matrix,
    plot_roc_curve,
    get_predictions,
    generate_comparison_table,
    plot_model_comparison
)


def run_single_experiment(
    model_type: str,
    initialization: str,
    config: dict,
    data_manager: TabularDataManager
) -> dict:
    """Run a single experiment."""
    print(f"\n{'='*50}")
    print(f"Running experiment: {model_type} | Initialization: {initialization}")
    print(f"{'='*50}\n")
    
    # Get dataloaders
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(
        batch_size=config["training"]["batch_size"]
    )
    
    # Create model
    input_dim = data_manager.datasets["train"].X.shape[1]
    hidden_dims = config["model"]["hidden_dims"]
    output_dim = config["model"]["output_dim"]
    
    if model_type == "sequential":
        model = SequentialMLP(input_dim, hidden_dims, output_dim, config["model"]["dropout"])
    else:
        model = CustomMLP(input_dim, hidden_dims, output_dim, config["model"]["dropout"])
        
    # Initialize weights
    initialize_weights(model, initialization)
    
    # Inspect parameters
    print("\n=== Parameter Inspection ===")
    state_dict, total_params, trainable_params = inspect_parameters(model)
    
    # Create trainer config
    trainer_config = {
        **config["training"],
        **config["logging"],
        "num_classes": output_dim,
        "experiment_name": f"part1_{model_type}_{initialization}"
    }
    
    trainer = Part1ClassificationTrainer(model, trainer_config)
    
    # Train
    trainer.train(train_loader, val_loader)
    
    # Evaluate
    test_results = trainer.evaluate(test_loader)
    
    # Get predictions
    y_true, y_pred, y_score = get_predictions(model, test_loader, trainer.device)
    
    # Plotting
    plot_training_history(trainer.history, "figures/part1", prefix=f"{model_type}_{initialization}_")
    plot_confusion_matrix(y_true, y_pred, data_manager.class_names, "figures/part1", prefix=f"{model_type}_{initialization}_")
    plot_roc_curve(y_true, y_score, "figures/part1", prefix=f"{model_type}_{initialization}_")
    
    # Print classification report
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=data_manager.class_names))
    
    # Collect results
    result = {
        "Model": model_type,
        "Initialization": initialization,
        "Accuracy": test_results["accuracy"],
        "Precision": test_results["precision"],
        "Recall": test_results["recall"],
        "F1": test_results["f1"],
        "Val Loss": trainer.best_val_loss,
        "Training Time (s)": trainer.training_time,
        "Parameters": total_params
    }
    
    return result


def main():
    # Configuration
    config = {
        "data": {
            "dataset_name": "breast_cancer",
            "test_size": 0.2,
            "val_size": 0.1,
            "random_state": 42
        },
        "model": {
            "hidden_dims": [64, 32],
            "output_dim": 2,
            "dropout": 0.5
        },
        "training": {
            "batch_size": 32,
            "epochs": 30,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "use_mixed_precision": False,
            "grad_clip": 1.0,
            "early_stopping_patience": 5,
            "scheduler": "cosine",
            "seed": 42,
            "device": "auto"
        },
        "logging": {
            "experiment_dir": "./experiments"
        }
    }
    
    # Load data
    print("Loading and preprocessing data...")
    data_manager = TabularDataManager(**config["data"])
    data_manager.preprocess()
    
    # Experiments to run
    experiments = [
        {"model_type": "sequential", "initialization": "xavier"},
        {"model_type": "sequential", "initialization": "normal"},
        {"model_type": "sequential", "initialization": "constant"},
        {"model_type": "custom", "initialization": "xavier"},
    ]
    
    # Run all experiments
    all_results = []
    for exp in experiments:
        result = run_single_experiment(exp["model_type"], exp["initialization"], config, data_manager)
        all_results.append(result)
        
    # Save and plot comparison
    results_df = pd.DataFrame(all_results)
    generate_comparison_table(results_df, "figures/part1", "part1_model_comparison")
    plot_model_comparison(results_df, "figures/part1")
    
    print("\n" + "="*50)
    print("All experiments completed!")
    print(f"Results saved to figures/part1/")
    print("="*50 + "\n")
    
    
if __name__ == "__main__":
    main()
