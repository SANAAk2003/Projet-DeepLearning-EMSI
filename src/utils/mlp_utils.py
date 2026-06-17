import torch
import torch.nn as nn
from typing import Dict, Tuple


def inspect_parameters(model: nn.Module, print_summary: bool = True) -> Tuple[Dict, int, int]:
    """
    Inspect model parameters: named_parameters, state_dict, parameter count.
    
    Args:
        model: PyTorch model
        print_summary: Whether to print summary
    
    Returns:
        Tuple of (state_dict, total_params, trainable_params)
    """
    # Get state_dict
    state_dict = model.state_dict()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if print_summary:
        print("\n=== Model Parameter Summary ===")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {total_params - trainable_params:,}\n")
        
        print("=== Named Parameters ===")
        for name, param in model.named_parameters():
            print(f"{name}: {param.shape} (requires_grad: {param.requires_grad})")
            
        print("\n=== State Dict Keys ===")
        for key in state_dict.keys():
            print(key)
            
    return state_dict, total_params, trainable_params


def initialize_weights(
    model: nn.Module,
    initialization: str = "xavier",
    mean: float = 0.0,
    std: float = 0.01,
    constant: float = 0.01
) -> None:
    """
    Initialize model weights.
    
    Args:
        model: PyTorch model
        initialization: Initialization type ("normal", "constant", "xavier")
        mean: Mean for normal initialization
        std: Std for normal initialization
        constant: Constant for constant initialization
    """
    def init_fn(m):
        if isinstance(m, nn.Linear):
            if initialization == "normal":
                nn.init.normal_(m.weight, mean=mean, std=std)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif initialization == "constant":
                nn.init.constant_(m.weight, constant)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif initialization == "xavier":
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
    model.apply(init_fn)
