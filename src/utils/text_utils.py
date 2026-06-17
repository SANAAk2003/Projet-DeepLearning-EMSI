from typing import List, Dict, Tuple
from collections import Counter
import torch


class Vocabulary:
    """Vocabulary class for text data."""
    
    def __init__(
        self,
        pad_token: str = "<pad>",
        sos_token: str = "<sos>",
        eos_token: str = "<eos>",
        unk_token: str = "<unk>",
        min_freq: int = 1
    ):
        """Initialize vocabulary.
        
        Args:
            pad_token: Padding token
            sos_token: Start of sequence token
            eos_token: End of sequence token
            unk_token: Unknown token
            min_freq: Minimum frequency for a token to be included
        """
        self.pad_token = pad_token
        self.sos_token = sos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.min_freq = min_freq
        
        self.token2idx: Dict[str, int] = {}
        self.idx2token: Dict[int, str] = {}
        
        # Initialize with special tokens
        self._init_special_tokens()
        
    def _init_special_tokens(self) -> None:
        """Add special tokens to vocabulary."""
        special_tokens = [self.pad_token, self.sos_token, self.eos_token, self.unk_token]
        for token in special_tokens:
            self.add_token(token)
            
    def add_token(self, token: str) -> None:
        """Add a single token to vocabulary."""
        if token not in self.token2idx:
            idx = len(self.token2idx)
            self.token2idx[token] = idx
            self.idx2token[idx] = token
            
    def build_vocab(self, texts: List[List[str]]) -> None:
        """Build vocabulary from list of tokenized texts.
        
        Args:
            texts: List of tokenized text samples
        """
        counter = Counter()
        for text in texts:
            counter.update(text)
            
        # Add tokens with frequency >= min_freq
        for token, freq in counter.items():
            if freq >= self.min_freq:
                self.add_token(token)
                
    def tokenize(self, text: str) -> List[str]:
        """Tokenize a text string.
        
        Args:
            text: Input text string
            
        Returns:
            List of tokens
        """
        # Simple tokenization: lowercase and split on whitespace
        return text.strip().lower().split()
    
    def numericalize(self, tokens: List[str], add_sos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert list of tokens to list of indices.
        
        Args:
            tokens: List of tokens
            add_sos: Whether to add SOS token at start
            add_eos: Whether to add EOS token at end
            
        Returns:
            List of token indices
        """
        idxs = []
        
        if add_sos:
            idxs.append(self.token2idx[self.sos_token])
            
        for token in tokens:
            idxs.append(self.token2idx.get(token, self.token2idx[self.unk_token]))
            
        if add_eos:
            idxs.append(self.token2idx[self.eos_token])
            
        return idxs
    
    def denumericalize(self, idxs: List[int], remove_special: bool = True) -> List[str]:
        """Convert list of indices back to list of tokens.
        
        Args:
            idxs: List of token indices
            remove_special: Whether to remove special tokens
            
        Returns:
            List of tokens
        """
        tokens = [self.idx2token[idx] for idx in idxs]
        
        if remove_special:
            special_tokens = {self.pad_token, self.sos_token, self.eos_token, self.unk_token}
            tokens = [token for token in tokens if token not in special_tokens]
            
        return tokens
    
    def __len__(self) -> int:
        return len(self.token2idx)


def collate_fn(
    batch: List[Tuple[List[int], List[int]]],
    pad_idx: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for DataLoader.
    
    Args:
        batch: List of (src_idxs, trg_idxs) tuples
        pad_idx: Padding index
        
    Returns:
        Tuple of (src_tensor, src_lengths, trg_tensor, trg_lengths)
    """
    src_batch, trg_batch = zip(*batch)
    
    src_lengths = torch.tensor([len(x) for x in src_batch])
    trg_lengths = torch.tensor([len(x) for x in trg_batch])
    
    # Pad sequences
    src_padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in src_batch],
        batch_first=True,
        padding_value=pad_idx
    )
    
    trg_padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in trg_batch],
        batch_first=True,
        padding_value=pad_idx
    )
    
    return src_padded, src_lengths, trg_padded, trg_lengths
