"""Validation: cheap structural checks and random-playout sanity filters."""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import (
    group_components,
    has_group,
    has_line,
    initial_bitboards,
    line_window_masks,
)
from .schema import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    MAX_CELLS,
    MAX_SIZE,
    MIN_SIZE,
    MODES,
    MOVEMENTS,
    PLACEMENTS,
    WIN_TYPES,
    PlayerRules,
    Ruleset,
    effective_player_rules,
    normalize,
)

# Engine imports are local to functions: the engine package imports the rules package.


def _eventual_windows_errs(rs: Ruleset, label: str, spec: PlayerRules, errs: list[str]) -> None:
    w, h, n = rs.width, rs.height, rs.width * rs.height
    unblocked = n - len(rs.blocked)
    if spec.win_type == "line":
        if not spec.directions:
            errs.append(f"{label}: line objective needs at least one direction")
        if spec.k < 3:
            errs.append(f"{label}: line k must be >= 3")
        if spec.k > max(w, h):
            errs.append(f"{label}: line k larger than the board")
        if not errs and not line_window_masks(rs, spec):
            errs.append(f"{label}: no unblocked line window exists")
    elif spec.win_type == "group":
        if spec.k < 3:
            errs.append(f"{label}: group k must be >= 3")
        if spec.k > unblocked:
            errs.append(f"{label}: group k larger than available cells")
        if spec.k <= unblocked and not any(len(c) >= spec.k for c in group_components(rs, spec)):
            errs.append(f"{label}: no connected group of size k can exist")
    elif spec.win_type == "majority":
        if spec.k != 0 or spec.directions or spec.group_diagonal:
            errs.append(f"{label}: majority objective should have k=0 and no directions")


def structural_errors(rs: Ruleset) -> list[str]:
    rs = normalize(rs)
    errs: list[str] = []
    w, h = rs.width, rs.height
    if not (isinstance(w, int) and isinstance(h, int)) or not (
        MIN_SIZE <= w <= MAX_SIZE and MIN_SIZE <= h <= MAX_SIZE
    ):
        return [f"board size {w}x{h} outside {MIN_SIZE}..{MAX_SIZE}"]
    n = w * h
    if n > MAX_CELLS:
        errs.append(f"board has {n} cells; max is {MAX_CELLS}")
    if any(c < 0 or c >= n for c in rs.blocked):
        errs.append("blocked cell out of range")
    if len(set(rs.blocked)) != len(rs.blocked):
        errs.append("duplicate blocked cells")
    if len(rs.blocked) > n - 4:
        errs.append("too many blocked cells")
    if rs.mode not in MODES:
        errs.append(f"unknown mode {rs.mode!r}")
    if rs.initial not in INITIALS:
        errs.append(f"unknown initial {rs.initial!r}")
    if errs:
        return errs

    spec0 = effective_player_rules(rs, 0)
    spec1 = effective_player_rules(rs, 1)
    specs = (("X", spec0), ("O", spec1))
    for label, spec in specs:
        if spec.win_type not in WIN_TYPES:
            errs.append(f"{label}: unknown win_type {spec.win_type!r}")
        if spec.placement is not None and spec.placement not in PLACEMENTS:
            errs.append(f"{label}: unknown placement {spec.placement!r}")
        if spec.movement is not None and spec.movement not in MOVEMENTS:
            errs.append(f"{label}: unknown movement {spec.movement!r}")
        if spec.capture is not None and spec.capture not in CAPTURES:
            errs.append(f"{label}: unknown capture {spec.capture!r}")
        if any(d not in DIRECTIONS for d in spec.directions):
            errs.append(f"{label}: unknown direction in {spec.directions!r}")
    if errs:
        return errs
    if spec0.win_type != spec1.win_type:
        errs.append("both players must share the same win_type (k, directions and misere may differ)")
    if spec0.win_type == "majority" and spec0.misere != spec1.misere:
        errs.append("majority objective needs the same misere setting for both players")

    # action repertoire consistency (mode is shared, abilities may differ per player)
    for label, spec in specs:
        if rs.mode == "place":
            if spec.placement is None:
                errs.append(f"{label}: mode=place needs a placement rule")
            if spec.movement is not None:
                errs.append(f"{label}: mode=place cannot use movement")
        elif rs.mode == "move":
            if spec.movement is None:
                errs.append(f"{label}: mode=move needs a movement rule")
            if spec.placement is not None:
                errs.append(f"{label}: mode=move cannot use placement")
        else:
            if spec.placement is None and spec.movement is None:
                errs.append(f"{label}: has no available action type in mode={rs.mode}")
            if rs.initial == "none" and spec.placement is None:
                errs.append(f"{label}: has no stones to move and no placement in mode={rs.mode}")
        if spec.capture == "replacement" and spec.placement == "gravity" and rs.mode != "move":
            errs.append(f"{label}: replacement capture is not supported together with gravity placement")
    if rs.mode == "place" and rs.initial != "none":
        errs.append("mode=place requires initial=none")
    if rs.mode == "move" and rs.initial == "none":
        errs.append("mode=move needs initial stones")
    if errs:
        return errs

    # objective consistency per player
    for label, spec in specs:
        _eventual_windows_errs(rs, label, spec, errs)
    if errs:
        return errs

    # initial setup
    if rs.initial == "corners":
        if 0 in rs.blocked or (n - 1) in rs.blocked:
            errs.append("initial corners are blocked")
    if rs.initial == "checker":
        p0, p1 = initial_bitboards(rs)
        if p0 == 0 or p1 == 0:
            errs.append("checker setup gives a player no stones")
    if rs.initial in ("corners", "checker") and not errs:
        boards = (initial_bitboards(rs)[0], initial_bitboards(rs)[1])
        for idx, (label, spec) in enumerate(specs):
            board = boards[idx]
            if spec.win_type == "line":
                if has_line(board, line_window_masks(rs, spec)):
                    errs.append(f"{label}: initial setup already contains a winning line")
            elif spec.win_type == "group":
                if has_group(board, spec.k, w, h, spec.group_diagonal):
                    errs.append(f"{label}: initial setup already contains a winning group")

    # pie rule
    if rs.pie_rule:
        if rs.initial != "none":
            errs.append("pie rule requires initial=none")
        if rs.mode == "move" or spec0.placement is None:
            errs.append("pie rule requires placement to be possible on the first move")

    # termination bound
    if not (n <= rs.max_turns <= 4 * n):
        errs.append(f"max_turns {rs.max_turns} should be between {n} and {4 * n}")
    return errs


def random_playout(compiled, rng: np.random.Generator) -> tuple[Any, int, int, int]:
    """Play uniformly random moves to the end.

    Returns (final_state, steps, sum_of_legal_action_counts, hit_step_cap).
    """
    from autogamer.engine.game import ONGOING, initial_state, legal_actions, step

    st = initial_state(compiled)
    steps = 0
    branching = 0
    cap = compiled.max_turns + 3
    while st.result == ONGOING and steps < cap:
        acts = legal_actions(compiled, st)
        if not acts:
            break
        branching += len(acts)
        st = step(compiled, st, acts[int(rng.integers(len(acts)))])
        steps += 1
    hit_cap = st.result == ONGOING
    return st, steps, branching, int(hit_cap)


def playout_stats(rs: Ruleset, playouts: int = 16, seed: int = 0) -> dict[str, Any]:
    from autogamer.engine.game import DRAW, ONGOING, compile_rules, initial_state, legal_actions

    compiled = compile_rules(rs)
    rng = np.random.default_rng(seed)
    st0 = initial_state(compiled)
    lengths: list[int] = []
    outcomes = [0, 0, 0]  # p0 win, p1 win, draw
    branch_sum = 0
    step_sum = 0
    hit_cap = 0
    for _ in range(playouts):
        st, steps, branching, capped = random_playout(compiled, rng)
        lengths.append(steps)
        step_sum += steps
        branch_sum += branching
        hit_cap += capped
        if st.result == DRAW:
            outcomes[2] += 1
        elif st.result == 0:
            outcomes[0] += 1
        elif st.result == 1:
            outcomes[1] += 1
    initial_actions = legal_actions(compiled, st0) if st0.result == ONGOING else []
    return {
        "playouts": playouts,
        "initial_terminal": st0.result != ONGOING,
        "initial_legal_actions": len(initial_actions),
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "max_length": int(max(lengths)) if lengths else 0,
        "hit_limit_rate": hit_cap / max(1, playouts),
        "p0_win_rate": outcomes[0] / playouts,
        "p1_win_rate": outcomes[1] / playouts,
        "draw_rate": outcomes[2] / playouts,
        "mean_branching": branch_sum / max(1, step_sum),
        "max_turns": compiled.max_turns,
    }


def validate_ruleset(
    rs: Ruleset, playouts: int = 12, seed: int = 0
) -> tuple[bool, list[str], dict[str, Any]]:
    """Structural checks plus cheap playout filters for degenerate games."""
    from autogamer.engine.game import DRAW, ONGOING, compile_rules, initial_state, legal_actions, step

    errors = structural_errors(rs)
    if errors:
        return False, errors, {}
    rs = normalize(rs)
    compiled = compile_rules(rs)
    st0 = initial_state(compiled)
    if st0.result != ONGOING:
        return False, ["game is already over at the initial position"], {}
    initial_actions = legal_actions(compiled, st0)
    if not initial_actions:
        return False, ["no legal actions at the initial position"], {}
    # reject trivial one-move wins for the first player
    for a in initial_actions:
        after = step(compiled, st0, a)
        if after.result == 0:
            return False, ["first player has an immediate winning move"], {}
    stats = playout_stats(rs, playouts=playouts, seed=seed)
    if stats["hit_limit_rate"] >= 0.8:
        return False, ["most random playouts run to the limit without finishing"], stats
    if stats["mean_length"] < 2.0:
        return False, ["games end almost immediately"], stats
    if stats["draw_rate"] >= 1.0 and stats["mean_length"] >= 0.7 * compiled.max_turns:
        return False, ["random playouts always draw at great length"], stats
    return True, [], stats
