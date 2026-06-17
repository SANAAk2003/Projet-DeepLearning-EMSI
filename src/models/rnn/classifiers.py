import torch
import torch.nn as nn
from typing import Tuple

from src.models.rnn.rnn_cells import (
    ManualRNNCell, ManualLSTMCell, ManualGRUCell,
    PyTorchRNNCellWrapper, PyTorchLSTMCellWrapper, PyTorchGRUCellWrapper
)


class RNNClassifier(nn.Module):
    """RNN-based sentiment classifier."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_classes: int = 2,
        cell_type: str = "manual_rnn",
        dropout: float = 0.5,
        bidirectional: bool = False
    ):
        """Initialize RNN Classifier.
        
        Args:
            vocab_size: Size of vocabulary
            embed_dim: Dimension of word embeddings
            hidden_size: Size of hidden state
            num_classes: Number of output classes
            cell_type: Type of cell to use (manual_rnn, manual_lstm, manual_gru,
                       pytorch_rnn, pytorch_lstm, pytorch_gru)
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional RNN
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.cell_type = cell_type
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Cell
        self.cell, self.is_lstm = self._get_cell(cell_type, embed_dim, hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Classifier
        self.fc = nn.Linear(self.num_directions * hidden_size, num_classes)
        
    def _get_cell(self, cell_type: str, input_size: int, hidden_size: int) -> Tuple[nn.Module, bool]:
        """Get cell based on cell_type."""
        cell_map = {
            "manual_rnn": (ManualRNNCell(input_size, hidden_size), False),
            "manual_lstm": (ManualLSTMCell(input_size, hidden_size), True),
            "manual_gru": (ManualGRUCell(input_size, hidden_size), False),
            "pytorch_rnn": (PyTorchRNNCellWrapper(input_size, hidden_size), False),
            "pytorch_lstm": (PyTorchLSTMCellWrapper(input_size, hidden_size), True),
            "pytorch_gru": (PyTorchGRUCellWrapper(input_size, hidden_size), False)
        }
        if cell_type not in cell_map:
            raise ValueError(f"Unknown cell type: {cell_type}")
        return cell_map[cell_type]
        
    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass of RNN Classifier.
        
        Args:
            x: Input tensor of token indices (batch_size, seq_len)
            lengths: Lengths of each sequence (batch_size)
            
        Returns:
            Logits tensor (batch_size, num_classes)
        """
        batch_size, seq_len = x.shape
        
        # Embedding
        x_embed = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        x_embed = self.dropout(x_embed)
        
        # Initialize hidden state
        device = x_embed.device
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        if self.is_lstm:
            c = torch.zeros(batch_size, self.hidden_size, device=device)
            
        # Process sequence
        outputs = []
        for t in range(seq_len):
            if self.is_lstm:
                h, c = self.cell(x_embed[:, t, :], h, c)
            else:
                h = self.cell(x_embed[:, t, :], h)
            outputs.append(h)
            
        outputs = torch.stack(outputs, dim=1)  # (batch_size, seq_len, hidden_size)
        
        # Take last relevant output
        idx = (lengths - 1).view(-1, 1).expand(-1, self.hidden_size).unsqueeze(1)
        last_output = outputs.gather(1, idx).squeeze(1)
        
        # Classify
        logits = self.fc(self.dropout(last_output))
        
        return logits
