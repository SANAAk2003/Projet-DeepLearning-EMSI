import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ManualRNNCell(nn.Module):
    """Manual implementation of a Simple RNN Cell."""
    
    def __init__(self, input_size: int, hidden_size: int):
        """Initialize Manual RNN Cell.
        
        Args:
            input_size: Size of input features
            hidden_size: Size of hidden state
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Weights
        self.W_xh = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hh = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_h = nn.Parameter(torch.zeros(hidden_size))
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        nn.init.xavier_normal_(self.W_xh)
        nn.init.xavier_normal_(self.W_hh)
        
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Forward pass of RNN cell.
        
        Args:
            x: Input tensor (batch_size, input_size)
            h_prev: Previous hidden state (batch_size, hidden_size)
            
        Returns:
            New hidden state (batch_size, hidden_size)
        """
        h_new = torch.tanh(x @ self.W_xh + h_prev @ self.W_hh + self.b_h)
        return h_new


class ManualLSTMCell(nn.Module):
    """Manual implementation of an LSTM Cell."""
    
    def __init__(self, input_size: int, hidden_size: int):
        """Initialize Manual LSTM Cell.
        
        Args:
            input_size: Size of input features
            hidden_size: Size of hidden state
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Weights for input, forget, cell, output gates
        self.W_x = nn.Parameter(torch.randn(input_size, 4 * hidden_size))
        self.W_h = nn.Parameter(torch.randn(hidden_size, 4 * hidden_size))
        self.b = nn.Parameter(torch.zeros(4 * hidden_size))
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        nn.init.xavier_normal_(self.W_x)
        nn.init.xavier_normal_(self.W_h)
        
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of LSTM cell.
        
        Args:
            x: Input tensor (batch_size, input_size)
            h_prev: Previous hidden state (batch_size, hidden_size)
            c_prev: Previous cell state (batch_size, hidden_size)
            
        Returns:
            Tuple of (new_hidden_state, new_cell_state)
        """
        # Compute all gates at once
        gates = x @ self.W_x + h_prev @ self.W_h + self.b
        
        # Split gates
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)
        
        # Apply activations
        i_gate = torch.sigmoid(i_gate)
        f_gate = torch.sigmoid(f_gate)
        g_gate = torch.tanh(g_gate)
        o_gate = torch.sigmoid(o_gate)
        
        # Compute new cell state
        c_new = f_gate * c_prev + i_gate * g_gate
        
        # Compute new hidden state
        h_new = o_gate * torch.tanh(c_new)
        
        return h_new, c_new


class ManualGRUCell(nn.Module):
    """Manual implementation of a GRU Cell."""
    
    def __init__(self, input_size: int, hidden_size: int):
        """Initialize Manual GRU Cell.
        
        Args:
            input_size: Size of input features
            hidden_size: Size of hidden state
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Weights for update, reset, candidate hidden
        self.W_xz = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hz = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_z = nn.Parameter(torch.zeros(hidden_size))
        
        self.W_xr = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hr = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_r = nn.Parameter(torch.zeros(hidden_size))
        
        self.W_xh = nn.Parameter(torch.randn(input_size, hidden_size))
        self.W_hh = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.b_h = nn.Parameter(torch.zeros(hidden_size))
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_normal_(param)
                
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """Forward pass of GRU cell.
        
        Args:
            x: Input tensor (batch_size, input_size)
            h_prev: Previous hidden state (batch_size, hidden_size)
            
        Returns:
            New hidden state (batch_size, hidden_size)
        """
        # Update gate
        z_gate = torch.sigmoid(x @ self.W_xz + h_prev @ self.W_hz + self.b_z)
        # Reset gate
        r_gate = torch.sigmoid(x @ self.W_xr + h_prev @ self.W_hr + self.b_r)
        # Candidate hidden state
        h_tilde = torch.tanh(x @ self.W_xh + (r_gate * h_prev) @ self.W_hh + self.b_h)
        # New hidden state
        h_new = (1 - z_gate) * h_prev + z_gate * h_tilde
        
        return h_new


class PyTorchRNNCellWrapper(nn.Module):
    """Wrapper for PyTorch's built-in RNNCell."""
    
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = nn.RNNCell(input_size, hidden_size)
        
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.cell(x, h_prev)


class PyTorchLSTMCellWrapper(nn.Module):
    """Wrapper for PyTorch's built-in LSTMCell."""
    
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = nn.LSTMCell(input_size, hidden_size)
        
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cell(x, (h_prev, c_prev))


class PyTorchGRUCellWrapper(nn.Module):
    """Wrapper for PyTorch's built-in GRUCell."""
    
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = nn.GRUCell(input_size, hidden_size)
        
    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        return self.cell(x, h_prev)
