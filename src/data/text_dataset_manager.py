from typing import Tuple, List
from datasets import load_dataset
import torch
from torch.utils.data import Dataset, DataLoader

from src.utils.text_utils import Vocabulary, collate_fn


class TranslationDataset(Dataset):
    """PyTorch Dataset for translation data."""
    
    def __init__(
        self,
        src_texts: List[List[str]],
        trg_texts: List[List[str]],
        src_vocab: Vocabulary,
        trg_vocab: Vocabulary
    ):
        """Initialize TranslationDataset.
        
        Args:
            src_texts: List of tokenized source texts
            trg_texts: List of tokenized target texts
            src_vocab: Source language vocabulary
            trg_vocab: Target language vocabulary
        """
        assert len(src_texts) == len(trg_texts), "Source and target texts must have same length!"
        self.src_texts = src_texts
        self.trg_texts = trg_texts
        self.src_vocab = src_vocab
        self.trg_vocab = trg_vocab
        
    def __len__(self) -> int:
        return len(self.src_texts)
    
    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        src_tokens = self.src_texts[idx]
        trg_tokens = self.trg_texts[idx]
        
        src_idxs = self.src_vocab.numericalize(src_tokens, add_sos=False, add_eos=True)
        trg_idxs = self.trg_vocab.numericalize(trg_tokens, add_sos=True, add_eos=True)
        
        return src_idxs, trg_idxs


class TextDatasetManager:
    """Manager for text/translation datasets."""
    
    def __init__(
        self,
        dataset_name: str = "tatoeba",
        lang_pair: str = "fra-eng",
        src_lang: str = "fr",
        trg_lang: str = "en",
        min_freq: int = 2,
        max_samples: int = 20000
    ):
        """Initialize TextDatasetManager.
        
        Args:
            dataset_name: Name of dataset from Hugging Face Datasets
            lang_pair: Language pair for Tatoeba
            src_lang: Source language code
            trg_lang: Target language code
            min_freq: Minimum frequency for vocabulary
            max_samples: Maximum number of samples to use
        """
        self.dataset_name = dataset_name
        self.lang_pair = lang_pair
        self.src_lang = src_lang
        self.trg_lang = trg_lang
        self.min_freq = min_freq
        self.max_samples = max_samples
        
        self.src_vocab = None
        self.trg_vocab = None
        self.datasets = {}
        
    def load_and_preprocess(self) -> None:
        """Load and preprocess dataset."""
        # Load dataset
        dataset = load_dataset(self.dataset_name, self.lang_pair)
        
        # Get all data
        data = dataset["train"]
        if self.max_samples is not None:
            data = data.select(range(min(self.max_samples, len(data))))
            
        # Split into train/val/test
        split_data = data.train_test_split(test_size=0.2, seed=42)
        test_data = split_data["test"]
        train_val_data = split_data["train"].train_test_split(test_size=0.125, seed=42)  # 0.125 * 0.8 = 0.1 val
        train_data = train_val_data["train"]
        val_data = train_val_data["test"]
        
        # Extract and tokenize texts
        splits = {
            "train": train_data,
            "val": val_data,
            "test": test_data
        }
        
        tokenized_splits = {}
        for split_name, split_data in splits.items():
            src_texts = []
            trg_texts = []
            
            for item in split_data["translation"]:
                src_texts.append(item[self.src_lang])
                trg_texts.append(item[self.trg_lang])
                
            # Tokenize
            src_tokenized = [self._tokenize(text) for text in src_texts]
            trg_tokenized = [self._tokenize(text) for text in trg_texts]
            
            tokenized_splits[split_name] = (src_tokenized, trg_tokenized)
            
        # Build vocabularies from training data
        train_src_tokenized, train_trg_tokenized = tokenized_splits["train"]
        self.src_vocab = Vocabulary(min_freq=self.min_freq)
        self.src_vocab.build_vocab(train_src_tokenized)
        self.trg_vocab = Vocabulary(min_freq=self.min_freq)
        self.trg_vocab.build_vocab(train_trg_tokenized)
        
        # Create datasets
        for split_name, (src_tokenized, trg_tokenized) in tokenized_splits.items():
            self.datasets[split_name] = TranslationDataset(
                src_tokenized, trg_tokenized, self.src_vocab, self.trg_vocab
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
        assert self.src_vocab is not None and self.trg_vocab is not None, "Run load_and_preprocess() first!"
        pad_idx = self.src_vocab.token2idx[self.src_vocab.pad_token]
        
        def collate_fn_wrapper(batch):
            return collate_fn(batch, pad_idx)
        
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
