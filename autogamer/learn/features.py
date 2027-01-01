"""State -> tensor features from the perspective of the player to move."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from autogamer.engine.game import CompiledRules, State

# Keyed by board geometry/mask, never by id(compiled): Python reuses object ids
# after CompiledRules instances are freed, which previously served a stale grid
# from a differently sized/blocked board in long single-process evaluations.
_BLOCKED_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_WIN_TYPE_FEATURES = ("line", "group", "majority", "royal", "area", "connect", "expr", "goal")
CONTEXT_DIM = 17


def rule_context_features(compiled: CompiledRules) -> np.ndarray:
    """Static rule-description vector so the network can condition on the game."""
    from autogamer.rules.complexity import program_complexity

    program = compiled.program
    setup = program.get("setup") or {}
    pieces = setup.get("pieces") or []
    ctx = np.zeros(CONTEXT_DIM, dtype=np.float32)
    ctx[0] = 1.0 if compiled.piece_mode else 0.0
    ctx[1] = 1.0 if compiled.go_mode else 0.0
    ctx[2] = 1.0 if getattr(compiled, "has_movement", False) else 0.0
    capture = any(spec.capture is not None for spec in compiled.specs)
    if compiled.piece_mode:
        capture = capture or any(
            str(pat.get("capture", "any")) in ("any", "capture")
            for piece in pieces
            for pat in piece.get("moves", [])
        )
    ctx[3] = 1.0 if capture else 0.0
    ctx[4] = 1.0 if getattr(compiled, "plan_pie_swap", False) else 0.0
    ctx[5] = 1.0 if getattr(compiled, "royal_check", False) else 0.0
    ctx[6] = 1.0 if compiled.specs[0] != compiled.specs[1] else 0.0
    win_type = compiled.specs[0].win_type
    for idx, wt in enumerate(_WIN_TYPE_FEATURES):
        if win_type == wt:
            ctx[7 + idx] = 1.0
    cx = program_complexity(program)
    ctx[15] = min(1.0, float(cx.get("score", 1)) / 10.0)
    blocked = (program.get("board") or {}).get("blocked") or []
    ctx[16] = float(len(blocked)) / max(1, compiled.n)
    return ctx


def _blocked_grid(compiled: CompiledRules) -> np.ndarray:
    key = (int(compiled.w), int(compiled.h), int(compiled.blocked_mask))
    arr = _BLOCKED_CACHE.get(key)
    if arr is None:
        bits = np.array(compiled.cell_bits, dtype=np.uint64)
        arr = ((np.uint64(compiled.blocked_mask) & bits) != 0).reshape(
            compiled.h, compiled.w
        ).astype(np.float32)
        _BLOCKED_CACHE[key] = arr
    return arr


def _scalar_dim(compiled: CompiledRules) -> int:
    extra = 1 if int(getattr(compiled, "action_points", 1) or 1) > 1 else 0
    extra += 2 if int(getattr(compiled, "phase_count", 1) or 1) > 1 else 0
    extra += 1 if str(getattr(compiled, "mode", "")) == "tempo" else 0
    extra += 2 if bool(getattr(compiled, "reserve_enabled", False)) else 0
    extra += 1 if bool(getattr(compiled, "chain_capture", False)) else 0
    extra += 2 if str(getattr(compiled, "topology", "square")) != "square" else 0
    return 3 + CONTEXT_DIM + extra


def feature_shapes(compiled: CompiledRules) -> tuple[tuple[int, int, int], int]:
    return (compiled.feature_channels, compiled.h, compiled.w), _scalar_dim(compiled)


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

    scalars has shape (B, 3 + CONTEXT_DIM): own stone fraction, opponent
    stone fraction, ply / max_turns, then the static rule-context vector
    returned by ``rule_context_features``.
    """
    w, h, n = compiled.w, compiled.h, compiled.n
    channels = compiled.feature_channels
    bits = np.array(compiled.cell_bits, dtype=np.uint64)
    blocked_grid = _blocked_grid(compiled)
    b = len(states)
    x = np.zeros((b, channels, h, w), dtype=np.float32)
    scalar_dim = _scalar_dim(compiled)
    scalars = np.zeros((b, scalar_dim), dtype=np.float32)
    context = rule_context_features(compiled)
    scalars[:, 3 : 3 + CONTEXT_DIM] = context
    piece_count = len(compiled.piece_ids) if compiled.piece_mode else 1
    blocked_idx = 2 * piece_count
    empty_idx = blocked_idx + 1
    seat_idx = blocked_idx + 2
    has_resources = bool(getattr(compiled, "has_piece_resources", False))
    res_start = 2 * piece_count + 3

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
        if has_resources:
            def _fill_resources(planes, player_resources, player_pieces, base_idx):
                for item in player_resources or ():
                    cell = int(item[0])
                    uses = int(item[1])
                    cd = int(item[2])
                    unavailable = cd > 0 or (uses >= 0 and uses <= 0)
                    t_found = -1
                    for ti, bb in enumerate(player_pieces):
                        if int(bb) & (1 << cell):
                            t_found = ti
                            break
                    cd_cfg = (
                        int(compiled.piece_cooldowns[t_found])
                        if t_found >= 0 and t_found < len(compiled.piece_cooldowns)
                        else 0
                    )
                    u_cfg = (
                        int(compiled.piece_max_uses[t_found])
                        if t_found >= 0 and t_found < len(compiled.piece_max_uses)
                        else 0
                    )
                    cd_norm = (
                        min(1.0, float(cd) / max(1.0, float(cd_cfg + 1)))
                        if cd > 0
                        else 0.0
                    )
                    use_pressure = (
                        max(0.0, min(1.0, 1.0 - float(uses) / max(1.0, float(u_cfg))))
                        if u_cfg > 0 and uses >= 0
                        else 0.0
                    )
                    activity = max(cd_norm, use_pressure)
                    cx, cy = cell % w, cell // w
                    if unavailable:
                        planes[base_idx, cy, cx] = 1.0
                    planes[base_idx + 1, cy, cx] = activity

            _fill_resources(x[i], st.resources0 if st.turn == 0 else st.resources1,
                            st.pieces0 if st.turn == 0 else st.pieces1, res_start)
            _fill_resources(x[i], st.resources1 if st.turn == 0 else st.resources0,
                            st.pieces1 if st.turn == 0 else st.pieces0, res_start + 2)
        scalars[i, 0] = own_bits.bit_count() / n
        scalars[i, 1] = opp_bits.bit_count() / n
        scalars[i, 2] = st.ply / max(1, compiled.max_turns)
        extra_idx = 3 + CONTEXT_DIM
        if int(getattr(compiled, "action_points", 1) or 1) > 1:
            ap = int(getattr(compiled, "action_points", 1) or 1)
            scalars[i, extra_idx] = (
                float(getattr(st, "actions_left", 0) or 0) / max(1, ap)
            )
            extra_idx += 1
        if int(getattr(compiled, "phase_count", 1) or 1) > 1:
            pc = int(getattr(compiled, "phase_count", 1) or 1)
            scalars[i, extra_idx] = float(getattr(st, "phase", 0) or 0) / max(1, pc - 1)
            scalars[i, extra_idx + 1] = min(
                1.0, float(getattr(st, "phase_plies", 0) or 0) / 20.0
            )
            extra_idx += 2
        if str(getattr(compiled, "mode", "")) == "tempo":
            scalars[i, extra_idx] = float(getattr(st, "tempo_stage", 0) or 0)
            extra_idx += 1
        if bool(getattr(compiled, "reserve_enabled", False)):
            ri = getattr(compiled, "reserve_initial", (0, 0))
            denom = max(1.0, float(max(ri[0], ri[1], 4)))
            own_r = int(getattr(st, "reserve0", 0) if st.turn == 0 else getattr(st, "reserve1", 0))
            opp_r = int(getattr(st, "reserve1", 0) if st.turn == 0 else getattr(st, "reserve0", 0))
            scalars[i, extra_idx] = own_r / denom
            scalars[i, extra_idx + 1] = opp_r / denom
            extra_idx += 2
        if bool(getattr(compiled, "chain_capture", False)):
            scalars[i, extra_idx] = (
                1.0 if int(getattr(st, "chain_cell", -1)) >= 0 else 0.0
            )
            extra_idx += 1
        topology = str(getattr(compiled, "topology", "square"))
        if topology != "square":
            scalars[i, extra_idx] = 1.0 if topology == "hex" else 0.0
            scalars[i, extra_idx + 1] = 1.0 if topology == "graph" else 0.0
    return x, scalars
