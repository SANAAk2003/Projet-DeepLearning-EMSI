import torch
import torch.nn as nn
import random
from typing import Tuple, Optional


class Encoder(nn.Module):
    """RNN Encoder for Seq2Seq."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.5,
        cell_type: str = "lstm",
        bidirectional: bool = False
    ):
        """Initialize Encoder.
        
        Args:
            vocab_size: Size of source vocabulary
            embed_dim: Dimension of word embeddings
            hidden_size: Size of hidden state
            num_layers: Number of RNN layers
            dropout: Dropout rate
            cell_type: Type of RNN cell (rnn, lstm, gru)
            bidirectional: Whether to use bidirectional RNN
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # RNN
        rnn_cls = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU
        }[cell_type]
        
        self.rnn = rnn_cls(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of Encoder.
        
        Args:
            src: Source tensor (batch_size, src_len)
            src_lengths: Lengths of source sequences (batch_size)
            
        Returns:
            Tuple of (outputs, hidden)
        """
        batch_size = src.shape[0]
        
        # Embedding
        embedded = self.dropout(self.embedding(src))
        
        # RNN
        if src_lengths is not None:
            embedded = nn.utils.rnn.pack_padded_sequence(
                embedded,
                src_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )
            
        outputs, hidden = self.rnn(embedded)
        
        if src_lengths is not None:
            outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
            
        # If bidirectional, sum or concatenate? Let's concatenate for now but adjust hidden
        if self.bidirectional and self.num_layers > 0:
            # For LSTM
            if self.cell_type == "lstm":
                h, c = hidden
                h = h.view(self.num_layers, 2, batch_size, self.hidden_size).sum(dim=1)
                c = c.view(self.num_layers, 2, batch_size, self.hidden_size).sum(dim=1)
                hidden = (h, c)
            else:
                hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_size).sum(dim=1)
                
        return outputs, hidden


class Decoder(nn.Module):
    """RNN Decoder for Seq2Seq."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.5,
        cell_type: str = "lstm"
    ):
        """Initialize Decoder.
        
        Args:
            vocab_size: Size of target vocabulary
            embed_dim: Dimension of word embeddings
            hidden_size: Size of hidden state
            num_layers: Number of RNN layers
            dropout: Dropout rate
            cell_type: Type of RNN cell (rnn, lstm, gru)
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type
        
        # Embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # RNN
        rnn_cls = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU
        }[cell_type]
        
        self.rnn = rnn_cls(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Classifier
        self.fc = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        trg: torch.Tensor,
        hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of Decoder.
        
        Args:
            trg: Target tensor (batch_size, 1) or (batch_size, trg_len)
            hidden: Hidden state from encoder
            
        Returns:
            Tuple of (predictions, hidden)
        """
        # If trg is (batch_size,), add a dimension
        if trg.dim() == 1:
            trg = trg.unsqueeze(1)
            
        # Embedding
        embedded = self.dropout(self.embedding(trg))
        
        # RNN
        outputs, hidden = self.rnn(embedded, hidden)
        
        # Predictions
        predictions = self.fc(outputs.squeeze(1))
        
        return predictions, hidden


class Seq2Seq(nn.Module):
    """Seq2Seq model with Teacher Forcing."""
    
    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        device: torch.device,
        teacher_forcing_ratio: float = 0.5
    ):
        """Initialize Seq2Seq.
        
        Args:
            encoder: Encoder object
            decoder: Decoder object
            device: Torch device
            teacher_forcing_ratio: Probability of using teacher forcing
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.teacher_forcing_ratio = teacher_forcing_ratio
        
    def forward(
        self,
        src: torch.Tensor,
        src_lengths: Optional[torch.Tensor],
        trg: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass of Seq2Seq.
        
        Args:
            src: Source tensor (batch_size, src_len)
            src_lengths: Lengths of source sequences (batch_size)
            trg: Target tensor (batch_size, trg_len)
            
        Returns:
            Predictions tensor (batch_size, trg_len, vocab_size)
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.vocab_size
        
        # Tensor to store predictions
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # Encode source
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        
        # First input to decoder is <sos> token
        decoder_input = trg[:, 0]
        
        for t in range(1, trg_len):
            # Decode
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            outputs[:, t, :] = decoder_output
            
            # Decide teacher forcing
            teacher_force = random.random() < self.teacher_forcing_ratio
            
            # Get next input
            top1 = decoder_output.argmax(1)
            decoder_input = trg[:, t] if teacher_force else top1
            
        return outputs
