import torch
import argparse
import os
import torch.nn as nn
from typing import Dict, Any

from src.data.imdb_dataset_manager import IMDBDatasetManager
from src.models.rnn.classifiers import RNNClassifier
from src.utils.utils import get_device


def load_checkpoint(checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        device: Torch device
        
    Returns:
        Checkpoint dictionary
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def predict_sentiment(
    text: str,
    model: nn.Module,
    vocab: object,
    device: torch.device
) -> str:
    """Predict sentiment for a single text.
    
    Args:
        text: Input text
        model: RNNClassifier
        vocab: Vocabulary object
        device: Torch device
        
    Returns:
        "Positive" or "Negative"
    """
    model.eval()
    
    # Preprocess text
    tokens = vocab.tokenize(text)
    token_ids = vocab.numericalize(tokens, add_sos=False, add_eos=True)
    src_tensor = torch.tensor(token_ids).unsqueeze(0).to(device)
    src_lengths = torch.tensor([len(token_ids)]).to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(src_tensor, src_lengths)
        probs = torch.softmax(logits, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        
    return "Positive" if pred_class == 1 else "Negative"


def main():
    parser = argparse.ArgumentParser(description="Sentiment Prediction with RNN")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--text", type=str, required=True, help="Input text to predict")
    args = parser.parse_args()
    
    # Load checkpoint
    device = get_device()
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    
    # Load vocab from checkpoint
    vocab = checkpoint.get("vocab", None)
    if vocab is None:
        # If vocab not in checkpoint, rebuild it
        print("Vocab not found in checkpoint, rebuilding...")
        data_manager = IMDBDatasetManager()
        data_manager.load_and_preprocess()
        vocab = data_manager.vocab
        
    # Initialize model
    model_config = {k: v for k, v in config.items() if k in ["embed_dim", "hidden_size", "cell_type", "num_classes", "dropout", "bidirectional"]}
    model = RNNClassifier(
        vocab_size=len(data_manager.vocab),
        **model_config
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Predict
    sentiment = predict_sentiment(args.text, model, vocab, device)
    print(f"\nInput Text: {args.text}")
    print(f"Predicted Sentiment: {sentiment}")


if __name__ == "__main__":
    main()
