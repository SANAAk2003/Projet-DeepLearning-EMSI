import torch
import argparse
import os
from typing import Dict, Any

from src.data.text_dataset_manager import TextDatasetManager
from src.models.rnn.seq2seq import Encoder, Decoder, Seq2Seq
from src.models.rnn.decoding import greedy_decode, beam_search_decode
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


def translate_sentence(
    text: str,
    model: Seq2Seq,
    src_vocab,
    trg_vocab,
    device: torch.device,
    decode_method: str = "greedy",
    beam_width: int = 3,
    max_len: int = 50
) -> str:
    """Translate a single sentence.
    
    Args:
        text: Input text (source language)
        model: Seq2Seq model
        src_vocab: Source vocabulary
        trg_vocab: Target vocabulary
        device: Torch device
        decode_method: 'greedy' or 'beam'
        beam_width: Beam width for beam search
        max_len: Max length of translation
        
    Returns:
        Translated text
    """
    model.eval()
    
    # Preprocess text
    tokens = src_vocab.tokenize(text)
    token_ids = src_vocab.numericalize(tokens, add_sos=False, add_eos=True)
    src_tensor = torch.tensor(token_ids).unsqueeze(0).to(device)
    src_lengths = torch.tensor([len(token_ids)]).to(device)
    
    # Decode
    with torch.no_grad():
        if decode_method == "greedy":
            pred_tokens = greedy_decode(model, src_tensor, src_lengths, trg_vocab, max_len, device)
        elif decode_method == "beam":
            pred_tokens = beam_search_decode(model, src_tensor, src_lengths, trg_vocab, beam_width, max_len, device)
        else:
            raise ValueError(f"Unknown decode method: {decode_method}")
            
    pred_text = " ".join(trg_vocab.denumericalize(pred_tokens, remove_special=True))
    return pred_text


def main():
    parser = argparse.ArgumentParser(description="Translation with Seq2Seq")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--text", type=str, required=True, help="Input text to translate")
    parser.add_argument("--decode", type=str, default="greedy", help="Decode method (greedy/beam)")
    parser.add_argument("--beam-width", type=int, default=3, help="Beam width")
    args = parser.parse_args()
    
    # Load checkpoint
    device = get_device()
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    
    # Load vocabularies from checkpoint
    src_vocab = checkpoint.get("src_vocab", None)
    trg_vocab = checkpoint.get("trg_vocab", None)
    
    if src_vocab is None or trg_vocab is None:
        # Rebuild vocabularies if not in checkpoint
        print("Vocabularies not found in checkpoint, rebuilding...")
        data_manager = TextDatasetManager()
        data_manager.load_and_preprocess()
        src_vocab = data_manager.src_vocab
        trg_vocab = data_manager.trg_vocab
    
    # Initialize model
    encoder = Encoder(
        vocab_size=len(src_vocab),
        **config["encoder"]
    )
    decoder = Decoder(
        vocab_size=len(trg_vocab),
        **config["decoder"]
    )
    model = Seq2Seq(encoder, decoder, device, teacher_forcing_ratio=0.0)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    
    # Translate
    translation = translate_sentence(
        args.text,
        model,
        src_vocab,
        trg_vocab,
        device,
        decode_method=args.decode,
        beam_width=args.beam_width
    )
    print(f"\nSource Text: {args.text}")
    print(f"Translation: {translation}")


if __name__ == "__main__":
    main()
