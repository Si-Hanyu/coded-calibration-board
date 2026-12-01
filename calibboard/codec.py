from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Iterable, Tuple

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

GRID_SIZE = 16
DATA_BYTES = 6
ECC_BYTES = 18
CODEWORD_BYTES = DATA_BYTES + ECC_BYTES

# (row, column) of each 4x4 solid locator. The interior locator is closer
# to the bottom-left locator than to the bottom-right locator.
CLASSIC_FINDER_ORIGINS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (12, 12),
    (12, 0),
    (8, 5),
)
BULLSEYE_FINDER_ORIGINS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (12, 12),
    (12, 0),
    (7, 2),
)
FINDER_LAYOUTS = {
    "classic": CLASSIC_FINDER_ORIGINS,
    "bullseye": BULLSEYE_FINDER_ORIGINS,
}
FINDER_ORIGINS = CLASSIC_FINDER_ORIGINS


class DecodeError(ValueError):
    """Raised when a marker cannot be decoded."""


@dataclass(frozen=True)
class MarkerPayload:
    row: int
    col: int
    spacing_mm: float

    def to_bytes(self) -> bytes:
        if not 0 <= self.row <= 255 or not 0 <= self.col <= 255:
            raise ValueError("row and col must be in [0, 255]")
        spacing_um = round(self.spacing_mm * 1000.0)
        if not 1 <= spacing_um <= 0xFFFFFFFF:
            raise ValueError("spacing_mm must map to uint32 micrometres")
        return struct.pack(">BBI", self.row, self.col, spacing_um)

    @classmethod
    def from_bytes(cls, value: bytes) -> "MarkerPayload":
        if len(value) != DATA_BYTES:
            raise ValueError("payload must contain exactly 6 bytes")
        row, col, spacing_um = struct.unpack(">BBI", value)
        return cls(row=row, col=col, spacing_mm=spacing_um / 1000.0)

    @property
    def physical_xy(self) -> Tuple[float, float]:
        return self.col * self.spacing_mm, self.row * self.spacing_mm

    def centered_physical_xy(
        self, board_rows: int, board_cols: int
    ) -> Tuple[float, float]:
        if board_rows < 1 or board_cols < 1:
            raise ValueError("board_rows and board_cols must be positive")
        return (
            (self.col - board_cols / 2.0) * self.spacing_mm,
            (self.row - board_rows / 2.0) * self.spacing_mm,
        )


def finder_cells(
    origins: Tuple[Tuple[int, int], ...],
) -> set[Tuple[int, int]]:
    return {
        (row + dy, col + dx)
        for row, col in origins
        for dy in range(4)
        for dx in range(4)
    }


FINDER_CELLS_BY_LAYOUT = {
    name: finder_cells(origins) for name, origins in FINDER_LAYOUTS.items()
}
FINDER_CELLS = FINDER_CELLS_BY_LAYOUT["classic"]
ALL_FINDER_CELLS = set().union(*FINDER_CELLS_BY_LAYOUT.values())
BULLSEYE_TARGET_CELLS = {
    (row, col) for row in range(6, 10) for col in range(6, 10)
}
RESERVED_CELLS_BY_LAYOUT = {
    "classic": FINDER_CELLS_BY_LAYOUT["classic"],
    "bullseye": (
        FINDER_CELLS_BY_LAYOUT["bullseye"] | BULLSEYE_TARGET_CELLS
    ),
}
ECC_BYTES_BY_LAYOUT = {"classic": 18, "bullseye": 16}
DATA_POSITIONS_BY_LAYOUT = {
    name: tuple(
        (row, col)
        for row in range(GRID_SIZE)
        for col in range(GRID_SIZE)
        if (row, col) not in RESERVED_CELLS_BY_LAYOUT[name]
    )
    for name in FINDER_LAYOUTS
}
DATA_POSITIONS = DATA_POSITIONS_BY_LAYOUT["classic"]

if any(
    len(DATA_POSITIONS_BY_LAYOUT[name])
    != (DATA_BYTES + ECC_BYTES_BY_LAYOUT[name]) * 8
    for name in FINDER_LAYOUTS
):
    raise RuntimeError("marker data capacity does not match its RS codeword")


def data_mask() -> np.ndarray:
    """Return a deterministic balanced 192-bit mask."""
    state = 0x6D2B79F5
    values = np.empty(len(DATA_POSITIONS), dtype=np.uint8)
    for index in range(len(values)):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        values[index] = state & 1
    return values


MASK = data_mask()
RS_CODECS = {
    name: RSCodec(ecc_bytes)
    for name, ecc_bytes in ECC_BYTES_BY_LAYOUT.items()
}
RS_CODEC = RS_CODECS["classic"]


def encode_codeword(
    payload: MarkerPayload,
    layout: str = "classic",
) -> bytes:
    if layout not in FINDER_LAYOUTS:
        raise ValueError(f"unknown marker layout: {layout}")
    encoded = bytes(RS_CODECS[layout].encode(payload.to_bytes()))
    expected_length = DATA_BYTES + ECC_BYTES_BY_LAYOUT[layout]
    if len(encoded) != expected_length:
        raise RuntimeError("unexpected Reed-Solomon codeword length")
    return encoded


def encode_grid(
    payload: MarkerPayload,
    layout: str = "classic",
) -> np.ndarray:
    if layout not in FINDER_LAYOUTS:
        raise ValueError(f"unknown marker layout: {layout}")
    finder = FINDER_CELLS_BY_LAYOUT[layout]
    positions = DATA_POSITIONS_BY_LAYOUT[layout]
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for row, col in finder:
        grid[row, col] = 1
    bits = np.unpackbits(
        np.frombuffer(encode_codeword(payload, layout), dtype=np.uint8)
    )
    bits ^= MASK[: len(bits)]
    for (row, col), bit in zip(positions, bits):
        grid[row, col] = bit
    return grid


def _grid_variants(grid: np.ndarray) -> Iterable[Tuple[np.ndarray, int, bool]]:
    for mirrored in (False, True):
        candidate = np.fliplr(grid) if mirrored else grid
        for rotation in range(4):
            yield np.rot90(candidate, rotation), rotation, mirrored


def _decode_canonical(grid: np.ndarray, layout: str) -> MarkerPayload:
    finder = FINDER_CELLS_BY_LAYOUT[layout]
    positions = DATA_POSITIONS_BY_LAYOUT[layout]
    finder_values = np.fromiter(
        (grid[row, col] for row, col in finder),
        dtype=np.uint8,
    )
    if np.count_nonzero(finder_values) < 58:
        raise DecodeError("locator blocks do not match")

    bits = np.fromiter(
        (grid[row, col] for row, col in positions),
        dtype=np.uint8,
    )
    codeword = np.packbits(bits ^ MASK[: len(bits)]).tobytes()
    try:
        decoded = RS_CODECS[layout].decode(codeword)[0]
    except ReedSolomonError as exc:
        raise DecodeError("Reed-Solomon correction failed") from exc
    return MarkerPayload.from_bytes(bytes(decoded))


def decode_grid(grid: np.ndarray) -> Tuple[MarkerPayload, int, bool]:
    """Decode a grid and return payload, CCW rotations, and mirror state."""
    values = np.asarray(grid, dtype=np.uint8)
    if values.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError("grid must have shape (16, 16)")
    values = (values > 0).astype(np.uint8)
    errors = []
    for candidate, rotation, mirrored in _grid_variants(values):
        for layout in FINDER_LAYOUTS:
            try:
                return _decode_canonical(candidate, layout), rotation, mirrored
            except DecodeError as exc:
                errors.append(str(exc))
    raise DecodeError("no orientation produced a valid marker: " + errors[-1])


def corrupt_codeword_cells(
    grid: np.ndarray, byte_indices: Iterable[int]
) -> np.ndarray:
    """Flip all eight bits of selected codeword bytes, useful for simulation."""
    result = np.asarray(grid, dtype=np.uint8).copy()
    for byte_index in byte_indices:
        if not 0 <= byte_index < CODEWORD_BYTES:
            raise ValueError("byte index out of range")
        for row, col in DATA_POSITIONS[byte_index * 8 : byte_index * 8 + 8]:
            result[row, col] ^= 1
    return result
