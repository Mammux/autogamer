"""Game engine for symmetric two-player rulesets on small rectangular boards.

Boards are two bitboards (one per player) over at most 36 cells.  Action ids are
global per board size:

* ``0 .. N-1``: place on a cell
* ``N .. N + N*N - 1``: move from ``(id - N) // N`` to ``(id - N) % N``
* ``N + N*N``: pie-rule swap (swap ownership of all stones; turn still passes)

``State.history`` stores the position keys visited so far (including the
initial position) so that threefold repetition can be detected as a draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from autogamer.rules.geometry import (
    DIR_VECTORS,
    has_group,
    has_line,
    initial_bitboards,
    line_window_masks,
    ortho_neighbors,
    ray_cells,
)
from autogamer.rules.schema import Ruleset, action_space_size, normalize

ONGOING = -1
DRAW = 2

_ORTHO_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_KING_DIRS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


@dataclass(frozen=True, slots=True)
class State:
    p0: int
    p1: int
    turn: int
    ply: int
    history: tuple[int, ...]
    result: int = ONGOING  # ONGOING, 0, 1, or DRAW (2)


class CompiledRules:
    __slots__ = (
        "rs",
        "w",
        "h",
        "n",
        "blocked_mask",
        "unblocked_mask",
        "cell_bits",
        "line_masks",
        "win_type",
        "k",
        "misere",
        "group_diagonal",
        "placement",
        "movement",
        "capture",
        "mode",
        "pie_rule",
        "initial",
        "max_turns",
        "ortho_nbrs",
        "king_nbrs",
        "king_nbr_masks",
        "move_kind",
        "move_nbrs",
        "move_rays",
        "capture_rays",
        "swap_action",
        "action_space",
    )

    def __init__(self, rs: Ruleset):
        rs = normalize(rs)
        self.rs = rs
        self.w = rs.width
        self.h = rs.height
        self.n = rs.width * rs.height
        n, w, h = self.n, self.w, self.h
        self.blocked_mask = 0
        for c in rs.blocked:
            self.blocked_mask |= 1 << c
        self.unblocked_mask = ((1 << n) - 1) & ~self.blocked_mask
        self.cell_bits = tuple(1 << c for c in range(n))
        self.line_masks = line_window_masks(rs)
        self.win_type = rs.win_type
        self.k = rs.k
        self.misere = rs.misere
        self.group_diagonal = rs.group_diagonal
        self.placement = rs.placement
        self.movement = rs.movement
        self.capture = rs.capture
        self.mode = rs.mode
        self.pie_rule = rs.pie_rule
        self.initial = rs.initial
        self.max_turns = rs.max_turns

        self.ortho_nbrs = tuple(tuple(ortho_neighbors(c, w, h)) for c in range(n))
        king_nbrs = []
        for c in range(n):
            x, y = c % w, c // w
            nb = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        nb.append(ny * w + nx)
            king_nbrs.append(tuple(nb))
        self.king_nbrs = tuple(king_nbrs)
        kms = []
        for c in range(n):
            m = 0
            for nb in self.king_nbrs[c]:
                m |= 1 << nb
            kms.append(m)
        self.king_nbr_masks = tuple(kms)

        mv = self.movement
        if mv in ("step", "king"):
            self.move_kind = "nbrs"
            self.move_nbrs = self.ortho_nbrs if mv == "step" else self.king_nbrs
            self.move_rays = ()
        elif mv in ("slide", "queen"):
            self.move_kind = "rays"
            dirs = _ORTHO_DIRS if mv == "slide" else _KING_DIRS
            self.move_rays = tuple(tuple(ray_cells(c, w, h, list(dirs))) for c in range(n))
            self.move_nbrs = ()
        elif mv == "any":
            self.move_kind = "any"
            self.move_nbrs = ()
            self.move_rays = ()
        else:
            self.move_kind = "none"
            self.move_nbrs = ()
            self.move_rays = ()

        self.capture_rays = tuple(
            tuple(ray_cells(c, w, h, list(_ORTHO_DIRS))) for c in range(n)
        )
        self.swap_action = n + n * n
        self.action_space = action_space_size(n)


@lru_cache(maxsize=512)
def _compile_cached(rs: Ruleset) -> CompiledRules:
    return CompiledRules(rs)


def compile_rules(rs: Ruleset) -> CompiledRules:
    return _compile_cached(normalize(rs))


def decode_action(compiled: CompiledRules, action: int) -> tuple[str, int, int]:
    """Return (kind, a, b): place -> (cell), move -> (src, dst), swap."""
    n = compiled.n
    if action < 0 or action >= compiled.action_space:
        raise ValueError(f"action {action} out of range")
    if action < n:
        return "place", action, -1
    if action < compiled.swap_action:
        q = action - n
        return "move", q // n, q % n
    return "swap", -1, -1


def position_key(compiled: CompiledRules, p0: int, p1: int, turn: int) -> int:
    return p0 | (p1 << compiled.n) | (turn << (2 * compiled.n))


def position_key_state(compiled: CompiledRules, state: State) -> int:
    return position_key(compiled, state.p0, state.p1, state.turn)


def _iter_bits(mask: int):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _expand_king(compiled: CompiledRules, mask: int) -> int:
    out = 0
    for c in _iter_bits(mask):
        out |= compiled.king_nbr_masks[c]
    return out


def _boards(compiled: CompiledRules, state: State) -> tuple[int, int, int, int]:
    """Return (own, opp, occupied, empty_unblocked) for the player to move."""
    if state.turn == 0:
        own, opp = state.p0, state.p1
    else:
        own, opp = state.p1, state.p0
    occupied = state.p0 | state.p1
    empty = compiled.unblocked_mask & ~occupied
    return own, opp, occupied, empty


def _placement_targets(compiled: CompiledRules, own: int, opp: int, empty: int) -> int:
    p = compiled.placement
    if p is None:
        return 0
    replace = compiled.capture == "replacement"
    if p == "any":
        return empty | (opp if replace else 0)
    if p in ("adjacent_own", "adjacent_stones"):
        base = own if p == "adjacent_own" else (own | opp)
        if base == 0:
            allowed = compiled.unblocked_mask
        else:
            allowed = _expand_king(compiled, base) & compiled.unblocked_mask
        return (allowed & empty) | ((allowed & opp) if replace else 0)
    if p == "gravity":
        w, h, blocked = compiled.w, compiled.h, compiled.blocked_mask
        targets = 0
        for x in range(w):
            for y in range(h - 1, -1, -1):
                c = y * w + x
                bit = 1 << c
                if blocked & bit:
                    continue
                if empty & bit:
                    targets |= bit
                    break
        return targets
    return 0


def _placement_actions(compiled: CompiledRules, own: int, opp: int, empty: int) -> list[int]:
    mask = _placement_targets(compiled, own, opp, empty)
    return list(_iter_bits(mask))


def _move_actions(compiled: CompiledRules, own: int, opp: int, empty: int) -> list[int]:
    kind = compiled.move_kind
    if kind == "none" or own == 0:
        return []
    n = compiled.n
    blocked = compiled.blocked_mask
    replace = compiled.capture == "replacement"
    base = n
    tactical = empty | (opp if replace else 0)
    out: list[int] = []
    if kind == "nbrs":
        nbrs = compiled.move_nbrs
        for src in _iter_bits(own):
            for dst in nbrs[src]:
                bit = 1 << dst
                if tactical & bit:
                    out.append(base + src * n + dst)
    elif kind == "rays":
        rays = compiled.move_rays
        for src in _iter_bits(own):
            for ray in rays[src]:
                for dst in ray:
                    bit = 1 << dst
                    if blocked & bit:
                        break
                    if own & bit:
                        break
                    if empty & bit:
                        out.append(base + src * n + dst)
                    elif opp & bit:
                        if replace:
                            out.append(base + src * n + dst)
                        break
    elif kind == "any":
        for src in _iter_bits(own):
            dests = tactical & ~(1 << src)
            for dst in _iter_bits(dests):
                out.append(base + src * n + dst)
    return out


def _compute_actions(compiled: CompiledRules, state: State) -> list[int]:
    own, opp, occupied, empty = _boards(compiled, state)
    mode = compiled.mode
    actions: list[int] = []
    if mode == "place":
        actions = _placement_actions(compiled, own, opp, empty)
    elif mode == "move":
        actions = _move_actions(compiled, own, opp, empty)
    elif mode == "both":
        actions = _placement_actions(compiled, own, opp, empty)
        actions += _move_actions(compiled, own, opp, empty)
    elif mode == "place_then_move":
        actions = _placement_actions(compiled, own, opp, empty)
        if not actions:
            actions = _move_actions(compiled, own, opp, empty)
    if compiled.pie_rule and state.ply == 1 and state.turn == 1 and occupied.bit_count() == 1:
        actions = actions + [compiled.swap_action]
    return actions


def legal_actions(compiled: CompiledRules, state: State) -> list[int]:
    if state.result != ONGOING:
        return []
    return _compute_actions(compiled, state)


def _opponent(compiled: CompiledRules, mover: int, p0: int, p1: int) -> tuple[int, int]:
    return (p0, p1) if mover == 0 else (p1, p0)


def _apply_capture(
    compiled: CompiledRules, own: int, opp: int, dest: int, kind: str
) -> tuple[int, int]:
    """Custodial removal or sandwich flipping around ``dest``."""
    captured = 0
    for ray in compiled.capture_rays[dest]:
        run = 0
        for cell in ray:
            bit = 1 << cell
            if opp & bit:
                run |= bit
            elif own & bit:
                if run:
                    captured |= run
                break
            else:
                break
    if captured == 0:
        return own, opp
    if kind == "custodian":
        return own, opp & ~captured
    # flip
    return own | captured, opp & ~captured


def apply_action(compiled: CompiledRules, state: State, action: int) -> tuple[int, int, int, int]:
    """Apply a legal action; return (p0, p1, mover, dest_cell) without resolving."""
    n = compiled.n
    mover = state.turn
    p0, p1 = state.p0, state.p1
    if action == compiled.swap_action:
        p0, p1 = p1, p0
        return p0, p1, mover, -1
    if state.turn == 0:
        own, opp = p0, p1
    else:
        own, opp = p1, p0
    replace = compiled.capture == "replacement"
    if action < n:
        dest = action
        bit = 1 << dest
        if opp & bit and replace:
            opp &= ~bit
        own |= bit
    else:
        q = action - n
        src, dest = q // n, q % n
        sbit = 1 << src
        dbit = 1 << dest
        own &= ~sbit
        if opp & dbit and replace:
            opp &= ~dbit
        own |= dbit
    if compiled.capture in ("custodian", "flip"):
        own, opp = _apply_capture(compiled, own, opp, dest, compiled.capture)
    if state.turn == 0:
        p0, p1 = own, opp
    else:
        p1, p0 = own, opp
    return p0, p1, mover, dest


def _has_win(compiled: CompiledRules, board: int) -> bool:
    if compiled.win_type == "line":
        return has_line(board, compiled.line_masks)
    if compiled.win_type == "group":
        return has_group(board, compiled.k, compiled.w, compiled.h, compiled.group_diagonal)
    return False


def _majority_winner(compiled: CompiledRules, p0: int, p1: int) -> int:
    c0, c1 = p0.bit_count(), p1.bit_count()
    if c0 == c1:
        return DRAW
    winner = 0 if c0 > c1 else 1
    if compiled.misere:
        winner = 1 - winner
    return winner


def _make_result(
    compiled: CompiledRules,
    p0: int,
    p1: int,
    next_turn: int,
    ply_new: int,
    history_new: tuple[int, ...],
    mover: int,
    immediate_winner: int | None,
) -> int:
    n = compiled.n
    if immediate_winner is not None:
        return immediate_winner
    full = (p0 | p1) & compiled.unblocked_mask == compiled.unblocked_mask
    if compiled.win_type == "majority":
        key = position_key(compiled, p0, p1, next_turn)
        rep = history_new.count(key) >= 3
        if full or ply_new >= compiled.max_turns or rep:
            return _majority_winner(compiled, p0, p1)
        probe = State(p0, p1, next_turn, ply_new, history_new, ONGOING)
        if not _compute_actions(compiled, probe):
            return _majority_winner(compiled, p0, p1)
        return ONGOING

    if ply_new >= compiled.max_turns:
        return DRAW
    key = position_key(compiled, p0, p1, next_turn)
    if history_new.count(key) >= 3:
        return DRAW
    probe = State(p0, p1, next_turn, ply_new, history_new, ONGOING)
    if not _compute_actions(compiled, probe):
        if full and compiled.movement is None:
            return DRAW
        return mover
    return ONGOING


def step(compiled: CompiledRules, state: State, action: int) -> State:
    if state.result != ONGOING:
        raise ValueError("cannot step a finished game")
    n = compiled.n
    p0, p1, mover, _dest = apply_action(compiled, state, action)
    next_turn = 1 - state.turn
    ply_new = state.ply + 1
    key = position_key(compiled, p0, p1, next_turn)
    history_new = state.history + (key,)

    immediate: int | None = None
    if compiled.win_type in ("line", "group"):
        mover_board = p0 if mover == 0 else p1
        if _has_win(compiled, mover_board):
            immediate = (1 - mover) if compiled.misere else mover

    result = _make_result(
        compiled, p0, p1, next_turn, ply_new, history_new, mover, immediate
    )
    return State(p0, p1, next_turn, ply_new, history_new, result)


def initial_state(compiled: CompiledRules) -> State:
    p0, p1 = initial_bitboards(compiled.rs)
    key0 = position_key(compiled, p0, p1, 0)
    st = State(p0, p1, 0, 0, (key0,), ONGOING)
    result = ONGOING
    if compiled.win_type in ("line", "group"):
        if _has_win(compiled, p0):
            result = 1 if compiled.misere else 0
        elif _has_win(compiled, p1):
            result = 0 if compiled.misere else 1
    if result == ONGOING:
        full = (p0 | p1) == compiled.unblocked_mask
        if compiled.win_type == "majority" and full:
            result = _majority_winner(compiled, p0, p1)
        elif not _compute_actions(compiled, st):
            if compiled.win_type == "majority":
                result = _majority_winner(compiled, p0, p1)
            elif full and compiled.movement is None:
                result = DRAW
            else:
                result = 1  # player to move (P0) loses immediately
    if result != ONGOING:
        st = State(st.p0, st.p1, st.turn, st.ply, st.history, result)
    return st


__all__ = [
    "CompiledRules",
    "DRAW",
    "ONGOING",
    "State",
    "action_space_size",
    "apply_action",
    "compile_rules",
    "decode_action",
    "initial_state",
    "legal_actions",
    "position_key",
    "position_key_state",
    "step",
]
