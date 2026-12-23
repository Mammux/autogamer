"""State -> tensor features from the perspective of the player to move."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from autogamer.engine.game import CompiledRules, State

_BLOCKED_CACHE: dict[int, np.ndarray] = {}


def _blocked_grid(compiled: CompiledRules) -> np.ndarray:
    key = id(compiled)
    arr = _BLOCKED_CACHE.get(key)
    if arr is None:
        bits = np.array(compiled.cell_bits, dtype=np.uint64)
        arr = ((np.uint64(compiled.blocked_mask) & bits) != 0).reshape(
            compiled.h, compiled.w
        ).astype(np.float32)
        _BLOCKED_CACHE[key] = arr
    return arr


def feature_shapes(compiled: CompiledRules) -> tuple[tuple[int, int, int], int]:
    return (compiled.feature_channels, compiled.h, compiled.w), 3


def batch_features(
    compiled: CompiledRules, states: Sequence[State]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, scalars) as float32 numpy arrays.

    For classic one-stone games, x has shape (B, 5, H, W): current player's
    stones, opponent stones, blocked cells, empty cells, and a constant seat
    plane (1 when the player to move is X / player 0, 0 when it is O).

    Piece games use ``2 * P + 3`` channels: for each of the P piece types one
    plane for the current player's pieces and one for the opponent's pieces,
    followed by blocked, empty and the seat plane.  For P = 1 this is exactly
    the classic 5-channel layout.

    scalars has shape (B, 3): own stone fraction, opponent stone fraction,
    ply / max_turns.
    """
    w, h, n = compiled.w, compiled.h, compiled.n
    channels = compiled.feature_channels
    bits = np.array(compiled.cell_bits, dtype=np.uint64)
    blocked_grid = _blocked_grid(compiled)
    b = len(states)
    x = np.zeros((b, channels, h, w), dtype=np.float32)
    scalars = np.zeros((b, 3), dtype=np.float32)
    piece_count = len(compiled.piece_ids) if compiled.piece_mode else 1
    blocked_idx = 2 * piece_count
    empty_idx = blocked_idx + 1
    seat_idx = blocked_idx + 2

    for i, st in enumerate(states):
        if st.turn == 0:
            own_bits, opp_bits = st.p0, st.p1
        else:
            own_bits, opp_bits = st.p1, st.p0
        own_grid = ((np.uint64(own_bits) & bits) != 0).reshape(h, w)
        opp_grid = ((np.uint64(opp_bits) & bits) != 0).reshape(h, w)
        if compiled.piece_mode:
            own_pieces = st.pieces0 if st.turn == 0 else st.pieces1
            opp_pieces = st.pieces1 if st.turn == 0 else st.pieces0
            for t in range(piece_count):
                x[i, 2 * t] = ((np.uint64(own_pieces[t]) & bits) != 0).reshape(h, w)
                x[i, 2 * t + 1] = ((np.uint64(opp_pieces[t]) & bits) != 0).reshape(h, w)
        else:
            x[i, 0] = own_grid
            x[i, 1] = opp_grid
        x[i, blocked_idx] = blocked_grid
        x[i, empty_idx] = ~(own_grid | opp_grid | (blocked_grid > 0))
        x[i, seat_idx] = 1.0 if st.turn == 0 else 0.0
        scalars[i, 0] = own_bits.bit_count() / n
        scalars[i, 1] = opp_bits.bit_count() / n
        scalars[i, 2] = st.ply / max(1, compiled.max_turns)
    return x, scalars
