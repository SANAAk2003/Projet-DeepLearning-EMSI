import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from src.models.rnn.seq2seq import Seq2Seq
from src.utils.text_utils import Vocabulary


def greedy_decode(
    model: Seq2Seq,
    src: torch.Tensor,
    src_lengths: Optional[torch.Tensor],
    trg_vocab: Vocabulary,
    max_len: int = 50,
    device: Optional[torch.device] = None
) -> List[int]:
    """Greedy decoding for Seq2Seq.
    
    Args:
        model: Seq2Seq model
        src: Source tensor (batch_size, src_len) - should be batch_size=1 for now
        src_lengths: Lengths of source sequence
        trg_vocab: Target vocabulary
        max_len: Maximum length of generated sequence
        device: Torch device
        
    Returns:
        List of generated token indices
    """
    if device is None:
        device = src.device
        
    model.eval()
    with torch.no_grad():
        # Encode
        encoder_outputs, hidden = model.encoder(src, src_lengths)
        
        # Initialize
        decoder_input = torch.tensor([trg_vocab.token2idx[trg_vocab.sos_token]], device=device)
        generated_tokens = []
        
        for _ in range(max_len):
            decoder_output, hidden = model.decoder(decoder_input, hidden)
            top1 = decoder_output.argmax(1)
            token = top1.item()
            generated_tokens.append(token)
            
            if token == trg_vocab.token2idx[trg_vocab.eos_token]:
                break
                
            decoder_input = top1
            
    return generated_tokens


def beam_search_decode(
    model: Seq2Seq,
    src: torch.Tensor,
    src_lengths: Optional[torch.Tensor],
    trg_vocab: Vocabulary,
    beam_width: int = 3,
    max_len: int = 50,
    device: Optional[torch.device] = None
) -> List[int]:
    """Beam search decoding for Seq2Seq.
    
    Args:
        model: Seq2Seq model
        src: Source tensor (batch_size, src_len) - should be batch_size=1 for now
        src_lengths: Lengths of source sequence
        trg_vocab: Target vocabulary
        beam_width: Number of beams to keep
        max_len: Maximum length of generated sequence
        device: Torch device
        
    Returns:
        List of generated token indices (best beam)
    """
    if device is None:
        device = src.device
        
    model.eval()
    with torch.no_grad():
        # Encode
        encoder_outputs, hidden = model.encoder(src, src_lengths)
        
        # Initialize beam
        sos_idx = trg_vocab.token2idx[trg_vocab.sos_token]
        eos_idx = trg_vocab.token2idx[trg_vocab.eos_token]
        
        # Beams are tuples (score, tokens, hidden_state)
        beams = [(0.0, [sos_idx], hidden)]
        completed_beams = []
        
        for _ in range(max_len):
            new_beams = []
            
            for score, tokens, hidden in beams:
                if tokens[-1] == eos_idx:
                    completed_beams.append((score, tokens, hidden))
                    continue
                    
                decoder_input = torch.tensor([tokens[-1]], device=device)
                decoder_output, new_hidden = model.decoder(decoder_input, hidden)
                
                # Get top-k predictions
                log_probs = torch.log_softmax(decoder_output, dim=1)
                top_log_probs, top_indices = torch.topk(log_probs, beam_width)
                
                for i in range(beam_width):
                    new_score = score + top_log_probs[0, i].item()
                    new_tokens = tokens + [top_indices[0, i].item()]
                    new_beams.append((new_score, new_tokens, new_hidden))
                    
            # Keep top beam_width beams
            new_beams.sort(key=lambda x: x[0], reverse=True)
            beams = new_beams[:beam_width]
            
            # Check if all beams are completed
            if all(tokens[-1] == eos_idx for _, tokens, _ in beams):
                break
                
        # Add remaining beams to completed
        completed_beams.extend([b for b in beams if b[1][-1] == eos_idx])
        
        # If no completed beams, take the longest one
        if not completed_beams:
            completed_beams = beams
            
        # Select best beam
        completed_beams.sort(key=lambda x: x[0] / len(x[1]), reverse=True)
        best_tokens = completed_beams[0][1]
        
        # Remove sos and eos tokens
        if best_tokens[0] == sos_idx:
            best_tokens = best_tokens[1:]
        if best_tokens and best_tokens[-1] == eos_idx:
            best_tokens = best_tokens[:-1]
            
    return best_tokens
