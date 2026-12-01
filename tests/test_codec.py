import numpy as np
import pytest

from calibboard.codec import (
    DecodeError,
    MarkerPayload,
    corrupt_codeword_cells,
    decode_grid,
    encode_grid,
)


def test_round_trip_all_orientations():
    payload = MarkerPayload(12, 34, 2.5)
    grid = encode_grid(payload)
    variants = [
        grid,
        np.rot90(grid),
        np.rot90(grid, 2),
        np.rot90(grid, 3),
        np.fliplr(grid),
    ]
    for variant in variants:
        assert decode_grid(variant)[0] == payload


def test_rs_corrects_nine_bad_bytes():
    payload = MarkerPayload(8, 9, 12.345)
    damaged = corrupt_codeword_cells(encode_grid(payload), range(9))
    assert decode_grid(damaged)[0] == payload


def test_rs_rejects_more_than_nine_bad_bytes():
    damaged = corrupt_codeword_cells(
        encode_grid(MarkerPayload(8, 9, 12.345)), range(10)
    )
    with pytest.raises(DecodeError):
        decode_grid(damaged)

