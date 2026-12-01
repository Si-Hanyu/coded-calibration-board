from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .codec import DecodeError

RING_BITS = 16
MAX_ROWS = 27
MAX_COLS = 27
MAX_TARGETS = MAX_ROWS * MAX_COLS


def _rotate(word: int, amount: int) -> int:
    amount %= RING_BITS
    return ((word << amount) | (word >> (RING_BITS - amount))) & 0xFFFF


def _reverse(word: int) -> int:
    return int(f"{word:016b}"[::-1], 2)


def _canonical(word: int) -> int:
    variants = []
    for mirrored_word in (word, _reverse(word)):
        variants.extend(_rotate(mirrored_word, amount) for amount in range(16))
    return min(variants)


def _build_codewords() -> Tuple[int, ...]:
    representatives = sorted({
        _canonical(word)
        for word in range(1 << RING_BITS)
        if 7 <= bin(word).count("1") <= 9
    })
    # Exclude periodic patterns whose orbit contains fewer than 16 rotations.
    candidates = [
        word
        for word in representatives
        if len({_rotate(word, amount) for amount in range(16)}) == 16
    ]
    candidate_set = set(candidates)
    selected = []
    forbidden = set()
    for word in candidates:
        if word in forbidden:
            continue
        selected.append(word)
        for bit in range(16):
            neighbour = _canonical(word ^ (1 << bit))
            if neighbour in candidate_set:
                forbidden.add(neighbour)
    if len(selected) < MAX_TARGETS:
        raise RuntimeError("not enough independent ring codewords")
    return tuple(selected[:MAX_TARGETS])


CODEWORDS = _build_codewords()
EXACT_LOOKUP: Dict[int, Tuple[int, int, bool]] = {}
for identity, codeword in enumerate(CODEWORDS):
    for mirrored in (False, True):
        base = _reverse(codeword) if mirrored else codeword
        for rotation in range(16):
            EXACT_LOOKUP[_rotate(base, rotation)] = (
                identity,
                rotation,
                mirrored,
            )

def encode_ring_bits(row: int, col: int) -> np.ndarray:
    if not 0 <= row < MAX_ROWS or not 0 <= col < MAX_COLS:
        raise ValueError("ring target row and col must be in [0, 26]")
    word = CODEWORDS[row * MAX_COLS + col]
    return np.array(
        [(word >> bit) & 1 for bit in range(15, -1, -1)],
        dtype=np.uint8,
    )


def decode_ring_bits(bits: np.ndarray) -> Tuple[int, int, int, bool, int]:
    values = np.asarray(bits, dtype=np.uint8)
    if values.shape != (RING_BITS,):
        raise ValueError("ring target code must contain 16 bits")
    word = 0
    for bit in values:
        word = (word << 1) | int(bit)
    result = EXACT_LOOKUP.get(word)
    if result is None:
        raise DecodeError("ring target is not a valid self-synchronizing codeword")
    identity, rotation, mirrored = result
    return (
        identity // MAX_COLS,
        identity % MAX_COLS,
        rotation,
        mirrored,
        0,
    )
