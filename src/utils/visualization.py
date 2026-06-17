import os
from typing import Dict, List, Optional, Any
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import torch
from torch.utils.data import DataLoader

sns.set_style("whitegrid")


def plot_training_history(
    history: Dict[str, List[float]],
    save_dir: str,
    prefix: str = "",
    show: bool = False
) -> None:
    """Plot training history (loss, accuracy, perplexity, etc.).
    
    Args:
        history: Training history dictionary
        save_dir: Directory to save figures
        prefix: Prefix for saved filenames
        show: Whether to show figures
    """
    # Plot loss curves
    if "train_loss" in history and "val_loss" in history:
        plt.figure(figsize=(10, 6))
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}loss_curves.png"), dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        
    # Plot accuracy curves
    if "train_acc" in history and "val_acc" in history:
        plt.figure(figsize=(10, 6))
        plt.plot(history["train_acc"], label="Train Accuracy")
        plt.plot(history["val_acc"], label="Val Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Training and Validation Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}accuracy_curves.png"), dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        
    # Plot perplexity curves
    if "train_ppl" in history and "val_ppl" in history:
        plt.figure(figsize=(10, 6))
        plt.plot(history["train_ppl"], label="Train Perplexity")
        plt.plot(history["val_ppl"], label="Val Perplexity")
        plt.xlabel("Epoch")
        plt.ylabel("Perplexity")
        plt.title("Training and Validation Perplexity")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}perplexity_curves.png"), dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        
    # Plot F1 curves
    if "train_f1" in history and "val_f1" in history:
        plt.figure(figsize=(10, 6))
        plt.plot(history["train_f1"], label="Train F1")
        plt.plot(history["val_f1"], label="Val F1")
        plt.xlabel("Epoch")
        plt.ylabel("F1 Score")
        plt.title("Training and Validation F1 Score")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}f1_curves.png"), dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()


def plot_model_comparison(
    results_df: pd.DataFrame,
    save_dir: str,
    show: bool = False
) -> None:
    """Plot model comparison charts.
    
    Args:
        results_df: DataFrame with model comparison results
        save_dir: Directory to save figures
        show: Whether to show figures
    """
    # Bar plots for metrics
    metrics = ["Accuracy", "Precision", "Recall", "F1", "Val Loss", "Training Time (s)", "Parameters"]
    for metric in metrics:
        if metric in results_df.columns:
            plt.figure(figsize=(10, 6))
            sns.barplot(x="Model", y=metric, data=results_df)
            plt.title(f"Model Comparison: {metric}")
            plt.xticks(rotation=15)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"comparison_{metric.lower().replace(' ', '_')}.png"), dpi=300, bbox_inches="tight")
            if show:
                plt.show()
            plt.close()


def plot_gradient_clipping_comparison(
    results_a: Dict[str, List[float]],  # With clipping
    results_b: Dict[str, List[float]],  # Without clipping
    save_dir: str,
    show: bool = False
) -> None:
    """Plot comparison of gradient clipping experiments.
    
    Args:
        results_a: History with gradient clipping
        results_b: History without gradient clipping
        save_dir: Directory to save figures
        show: Whether to show figures
    """
    # Loss comparison
    plt.figure(figsize=(10, 6))
    plt.plot(results_a["train_loss"], label="Train (With Clipping)")
    plt.plot(results_a["val_loss"], label="Val (With Clipping)")
    plt.plot(results_b["train_loss"], label="Train (Without Clipping)", linestyle="--")
    plt.plot(results_b["val_loss"], label="Val (Without Clipping)", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Gradient Clipping Comparison: Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "grad_clip_loss_comparison.png"), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    
    # Accuracy comparison (if available)
    if "train_acc" in results_a and "train_acc" in results_b:
        plt.figure(figsize=(10, 6))
        plt.plot(results_a["train_acc"], label="Train (With Clipping)")
        plt.plot(results_a["val_acc"], label="Val (With Clipping)")
        plt.plot(results_b["train_acc"], label="Train (Without Clipping)", linestyle="--")
        plt.plot(results_b["val_acc"], label="Val (Without Clipping)", linestyle="--")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Gradient Clipping Comparison: Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "grad_clip_acc_comparison.png"), dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()


def generate_comparison_table(
    results_df: pd.DataFrame,
    save_dir: str,
    filename: str = "comparison_table.tex"
) -> None:
    """Generate LaTeX comparison table.
    
    Args:
        results_df: DataFrame with comparison results
        save_dir: Directory to save table
        filename: Name of saved file
    """
    # Save as CSV
    results_df.to_csv(os.path.join(save_dir, filename.replace(".tex", ".csv")), index=False)
    # Save as LaTeX
    results_df.style.to_latex(os.path.join(save_dir, filename))
    # Print markdown table
    print("\nComparison Table (Markdown):")
    print(results_df.to_markdown(index=False))


def count_parameters(model: torch.nn.Module) -> int:
    """Count number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_dir: str,
    prefix: str = "",
    show: bool = False
) -> None:
    """Plot confusion matrix."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}confusion_matrix.png"), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_dir: str,
    prefix: str = "",
    show: bool = False
) -> None:
    """Plot ROC curve (binary)."""
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}roc_curve.png"), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def get_predictions(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get predictions and true labels from model.
    
    Args:
        model: PyTorch model
        test_loader: Test data loader
        device: Torch device
        
    Returns:
        Tuple of (y_true, y_pred, y_score)
    """
    model.eval()
    y_true = []
    y_pred = []
    y_score = []
    
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_score.extend(probs[:, 1].cpu().numpy())
            
    return np.array(y_true), np.array(y_pred), np.array(y_score)


def visualize_kernels(
    model: torch.nn.Module,
    layer_name: str,
    save_dir: str,
    prefix: str = ""
) -> None:
    """
    Visualize the kernels/filters of a convolutional layer.
    
    Args:
        model: PyTorch model
        layer_name: Name of the convolutional layer
        save_dir: Directory to save the figure
        prefix: Prefix for saved filename
    """
    # Get the layer
    layer = None
    for name, module in model.named_modules():
        if name == layer_name and isinstance(module, nn.Conv2d):
            layer = module
            break
            
    if layer is None:
        print(f"Layer {layer_name} not found!")
        return
        
    # Get kernels
    kernels = layer.weight.detach().cpu()
    out_channels, in_channels, kH, kW = kernels.shape
    
    # Plot
    num_plots = min(out_channels, 16)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for i in range(num_plots):
        ax = axes[i//4, i%4]
        if in_channels == 1:
            ax.imshow(kernels[i, 0], cmap="gray")
        else:
            # For RGB, just show first channel
            ax.imshow(kernels[i, 0], cmap="gray")
        ax.axis("off")
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{prefix}kernels.png"), dpi=300, bbox_inches="tight")
    plt.close()


def visualize_feature_maps(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    layer_names: list,
    save_dir: str,
    prefix: str = ""
) -> None:
    """
    Visualize feature maps from specified layers.
    
    Args:
        model: PyTorch model
        sample_input: Sample input tensor (1, C, H, W)
        layer_names: List of layer names to visualize
        save_dir: Directory to save figures
        prefix: Prefix for saved filenames
    """
    # Forward hook to get activations
    activations = {}
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook
        
    # Register hooks
    hooks = []
    for name, module in model.named_modules():
        if name in layer_names:
            hooks.append(module.register_forward_hook(get_activation(name)))
            
    # Forward pass
    model.eval()
    with torch.no_grad():
        model(sample_input)
        
    # Remove hooks
    for hook in hooks:
        hook.remove()
        
    # Visualize each layer
    for layer_name in layer_names:
        if layer_name not in activations:
            continue
            
        fmap = activations[layer_name][0].cpu()  # Get first sample in batch
        num_channels = fmap.shape[0]
        
        # Plot
        num_plots = min(num_channels, 16)
        fig, axes = plt.subplots(4, 4, figsize=(10, 10))
        for i in range(num_plots):
            ax = axes[i//4, i%4]
            ax.imshow(fmap[i], cmap="viridis")
            ax.axis("off")
            
        plt.suptitle(f"Feature Maps - {layer_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{prefix}{layer_name}_feature_maps.png"), dpi=300, bbox_inches="tight")
        plt.close()
