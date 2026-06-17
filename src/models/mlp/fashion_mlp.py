import torch
import torch.nn as nn


class FashionMLP(nn.Module):
    """
    Simple MLP for FashionMNIST classification.
    """
    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: list = [512, 256],
        num_classes: int = 10,
        dropout: float = 0.5
    ):
        super().__init__()
        self.input_size = input_size
        layers = []
        
        in_dim = input_size
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
            
        layers.append(nn.Linear(in_dim, num_classes))
        
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1)
        return self.model(x)
