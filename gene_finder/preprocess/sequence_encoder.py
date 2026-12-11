"""
DNA Sequence Encoding Module using BioEnc.

This module provides functions for encoding DNA sequences into numerical tokens
using the BioEnc library for high-performance parallel processing.
"""

__all__ = [
    "encode_sequence",
    "reverse_complement",
    "FORWARD_STRAND",
    "REVERSE_STRAND",
    "PAD_TOKEN",
    "N_TOKEN",
    "A_TOKEN",
    "C_TOKEN",
    "G_TOKEN",
    "T_TOKEN",
]

import bioenc
import numpy as np

# --- Constants ---
FORWARD_STRAND = 1
REVERSE_STRAND = -1
_STRAND_MODE = {FORWARD_STRAND: "forward", REVERSE_STRAND: "revcomp"}

# Canonical k=1 token ids - the single source of truth for the BioEnc codec
# contract (mirrors bioenc.get_vocab(k=1): {<PAD>:0, N:1, A:2, C:3, G:4, T:5}).
# Importers must use these rather than re-declaring them.
PAD_TOKEN = 0
N_TOKEN = 1
A_TOKEN = 2
C_TOKEN = 3
G_TOKEN = 4
T_TOKEN = 5


def encode_sequence(
    sequence: str,
    strand: int = FORWARD_STRAND,
    start_position: int = 0,
) -> np.ndarray:
    """
    Encode a single DNA sequence into a numpy array of nucleotide indices.

    Uses BioEnc directly (OpenMP-accelerated).
    Token mapping: PAD=0, N=1, A=2, C=3, G=4, T=5.

    Args:
        sequence: DNA sequence string (A, C, G, T, or N for unknown).
        strand: FORWARD_STRAND (1) or REVERSE_STRAND (-1).
        start_position: Starting position for reading frame (0, 1, or 2).

    Returns:
        numpy uint8 array of token indices.
    """
    if len(sequence) < 1:
        return np.array([], dtype=np.uint8)

    if start_position < 0:
        raise ValueError("start_position must be non-negative")
    start_position = int(start_position)

    strand_mode = _STRAND_MODE.get(strand)
    if strand_mode is None:
        raise ValueError(f"strand must be {FORWARD_STRAND} or {REVERSE_STRAND}")

    seq_bytes = np.frombuffer(sequence.upper().encode(), dtype=np.uint8)
    tokens = bioenc.tokenize_dna(seq_bytes, k=1, stride=1, strand=strand_mode)

    return tokens[start_position:].astype(np.uint8)


def reverse_complement(seq: str) -> str:
    """Reverse complement via BioEnc (upper-cases; U pairs as T; other non-ACGT -> N)."""
    if not seq:
        return ""
    seq_bytes = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    rc_bytes = bioenc.reverse_complement_dna(seq_bytes)
    return rc_bytes.tobytes().decode("ascii")
