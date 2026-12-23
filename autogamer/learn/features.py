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
        bits = np.array(compiled.cell_bits, dtype=np.int64)
        arr = ((compiled.blocked_mask & bits) != 0).reshape(compiled.h, compiled.w).astype(np.float32)
        _BLOCKED_CACHE[key] = arr
    return arr


def feature_shapes(compiled: CompiledRules) -> tuple[tuple[int, int, int], int]:
    return (5, compiled.h, compiled.w), 3


def batch_features(
    compiled: CompiledRules, states: Sequence[State]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, scalars) as float32 numpy arrays.

    x has shape (B, 5, H, W): current player's stones, opponent stones, blocked
    cells, empty cells, and a constant seat plane (1 when the player to move is
    X / player 0, 0 when it is O / player 1; needed for asymmetric rules).
    scalars has shape (B, 3): own stone fraction, opponent stone fraction,
    ply / max_turns.
    """
    w, h, n = compiled.w, compiled.h, compiled.n
    bits = np.array(compiled.cell_bits, dtype=np.int64)
    blocked_grid = _blocked_grid(compiled)
    b = len(states)
    x = np.zeros((b, 5, h, w), dtype=np.float32)
    scalars = np.zeros((b, 3), dtype=np.float32)
    for i, st in enumerate(states):
        if st.turn == 0:
            own, opp = st.p0, st.p1
        else:
            own, opp = st.p1, st.p0
        own_grid = ((own & bits) != 0).reshape(h, w)
        opp_grid = ((opp & bits) != 0).reshape(h, w)
        x[i, 0] = own_grid
        x[i, 1] = opp_grid
        x[i, 2] = blocked_grid
        x[i, 3] = ~(own_grid | opp_grid | (blocked_grid > 0))
        x[i, 4] = 1.0 if st.turn == 0 else 0.0
        scalars[i, 0] = own.bit_count() / n
        scalars[i, 1] = opp.bit_count() / n
        scalars[i, 2] = st.ply / max(1, compiled.max_turns)
    return x, scalars
