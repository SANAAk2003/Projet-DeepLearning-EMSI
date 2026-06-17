from typing import Tuple, List
from datasets import load_dataset
import torch
from torch.utils.data import Dataset, DataLoader

from src.utils.text_utils import Vocabulary


class IMDBDataset(Dataset):
    """PyTorch Dataset for IMDb sentiment classification."""
    
    def __init__(
        self,
        texts: List[List[str]],
        labels: List[int],
        vocab: Vocabulary
    ):
        """Initialize IMDBDataset.
        
        Args:
            texts: List of tokenized text samples
            labels: List of sentiment labels (0 or 1)
            vocab: Vocabulary object
        """
        assert len(texts) == len(labels), "Texts and labels must have same length!"
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        tokens = self.texts[idx]
        label = self.labels[idx]
        idxs = self.vocab.numericalize(tokens, add_sos=False, add_eos=True)
        return idxs, label


def collate_fn_imdb(
    batch: List[Tuple[List[int], int]],
    pad_idx: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for IMDb DataLoader.
    
    Args:
        batch: List of (token_idxs, label) tuples
        pad_idx: Padding index
        
    Returns:
        Tuple of (text_tensor, text_lengths, label_tensor)
    """
    text_batch, label_batch = zip(*batch)
    
    text_lengths = torch.tensor([len(x) for x in text_batch])
    label_tensor = torch.tensor(label_batch, dtype=torch.long)
    
    text_padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in text_batch],
        batch_first=True,
        padding_value=pad_idx
    )
    
    return text_padded, text_lengths, label_tensor


class IMDBDatasetManager:
    """Manager for IMDb sentiment classification dataset."""
    
    def __init__(
        self,
        min_freq: int = 2,
        max_seq_len: int = 256,
        max_samples: int = None
    ):
        """Initialize IMDBDatasetManager.
        
        Args:
            min_freq: Minimum frequency for vocabulary
            max_seq_len: Maximum sequence length for truncation
            max_samples: Maximum number of samples to use
        """
        self.min_freq = min_freq
        self.max_seq_len = max_seq_len
        self.max_samples = max_samples
        
        self.vocab = None
        self.datasets = {}
        
    def load_and_preprocess(self) -> None:
        """Load and preprocess IMDb dataset."""
        # Load dataset
        dataset = load_dataset("imdb")
        
        # Process splits
        splits = {
            "train": dataset["train"],
            "test": dataset["test"]
        }
        
        tokenized_splits = {}
        for split_name, split_data in splits.items():
            texts = []
            labels = []
            
            # Take subset if max_samples is set
            if self.max_samples is not None:
                split_data = split_data.select(range(min(self.max_samples, len(split_data))))
                
            for item in split_data:
                tokens = self._tokenize(item["text"])
                # Truncate long sequences
                if len(tokens) > self.max_seq_len:
                    tokens = tokens[:self.max_seq_len]
                texts.append(tokens)
                labels.append(item["label"])
                
            tokenized_splits[split_name] = (texts, labels)
            
        # Split train into train/val
        train_texts, train_labels = tokenized_splits["train"]
        # Simple split: 90% train, 10% val
        val_size = int(0.1 * len(train_texts))
        indices = torch.randperm(len(train_texts))
        
        val_texts = [train_texts[i] for i in indices[:val_size]]
        val_labels = [train_labels[i] for i in indices[:val_size]]
        train_texts = [train_texts[i] for i in indices[val_size:]]
        train_labels = [train_labels[i] for i in indices[val_size:]]
        
        tokenized_splits["train"] = (train_texts, train_labels)
        tokenized_splits["val"] = (val_texts, val_labels)
        
        # Build vocabulary from training data
        self.vocab = Vocabulary(min_freq=self.min_freq)
        self.vocab.build_vocab(tokenized_splits["train"][0])
        
        # Create datasets
        for split_name, (texts, labels) in tokenized_splits.items():
            self.datasets[split_name] = IMDBDataset(
                texts, labels, self.vocab
            )
            
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization function."""
        return text.strip().lower().split()
    
    def get_dataloaders(
        self,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = True
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get train/val/test dataloaders.
        
        Args:
            batch_size: Batch size
            num_workers: Number of workers for DataLoader
            pin_memory: Whether to pin memory for GPU
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        assert self.vocab is not None, "Run load_and_preprocess() first!"
        pad_idx = self.vocab.token2idx[self.vocab.pad_token]
        
        def collate_fn_wrapper(batch):
            return collate_fn_imdb(batch, pad_idx)
        
        dataloaders = {}
        for split_name, dataset in self.datasets.items():
            shuffle = split_name == "train"
            dataloaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=collate_fn_wrapper
            )
            
        return dataloaders["train"], dataloaders["val"], dataloaders["test"]
