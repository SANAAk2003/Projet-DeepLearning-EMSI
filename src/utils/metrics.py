import torch
from typing import List, Dict, Tuple
from sacrebleu import corpus_bleu
from src.utils.text_utils import Vocabulary


def compute_bleu_score(
    predictions: List[List[str]],
    references: List[List[str]],
    tokenize: str = "none"
) -> float:
    """Compute BLEU score using sacrebleu.
    
    Args:
        predictions: List of predicted token sequences
        references: List of reference token sequences
        tokenize: Tokenization method for sacrebleu
        
    Returns:
        BLEU score
    """
    # Convert to strings
    pred_strs = [" ".join(pred) for pred in predictions]
    ref_strs = [[" ".join(ref) for ref in references]]
    return corpus_bleu(pred_strs, ref_strs, tokenize=tokenize).score


def batch_translate(
    model,
    src,
    src_lengths,
    src_vocab: Vocabulary,
    trg_vocab: Vocabulary,
    decode_method: str = "greedy",
    beam_width: int = 3,
    max_len: int = 50,
    device = None
) -> List[List[str]]:
    """Translate a batch of sentences using specified decode method.
    
    Args:
        model: Seq2Seq model
        src: Source tensor
        src_lengths: Source lengths
        src_vocab: Source vocabulary
        trg_vocab: Target vocabulary
        decode_method: 'greedy' or 'beam'
        beam_width: Beam width for beam search
        max_len: Max length
        device: Torch device
        
    Returns:
        List of predicted token sequences
    """
    from src.models.rnn.decoding import greedy_decode, beam_search_decode
    
    predictions = []
    model.eval()
    with torch.no_grad():
        for i in range(src.shape[0]):
            src_single = src[i:i+1]
            src_len_single = src_lengths[i:i+1] if src_lengths is not None else None
            
            if decode_method == "greedy":
                pred_tokens = greedy_decode(
                    model,
                    src_single,
                    src_len_single,
                    trg_vocab,
                    max_len,
                    device
                )
            elif decode_method == "beam":
                pred_tokens = beam_search_decode(
                    model,
                    src_single,
                    src_len_single,
                    trg_vocab,
                    beam_width,
                    max_len,
                    device
                )
            else:
                raise ValueError(f"Unknown decode method: {decode_method}")
                
            pred_text = trg_vocab.denumericalize(pred_tokens, remove_special=True)
            predictions.append(pred_text)
            
    return predictions
