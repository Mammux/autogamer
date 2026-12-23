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
    Ruleset,
    normalize,
)

# Engine imports are local to functions: the engine package imports the rules package.


def structural_errors(rs: Ruleset) -> list[str]:
    rs = normalize(rs)
    errs: list[str] = []
    w, h, n = rs.width, rs.height, rs.width * rs.height
    if not (isinstance(w, int) and isinstance(h, int)) or not (MIN_SIZE <= w <= MAX_SIZE and MIN_SIZE <= h <= MAX_SIZE):
        return [f"board size {w}x{h} outside {MIN_SIZE}..{MAX_SIZE}"]
    if n > MAX_CELLS:
        errs.append(f"board has {n} cells; max is {MAX_CELLS}")
    if any(c < 0 or c >= n for c in rs.blocked):
        errs.append("blocked cell out of range")
    if len(set(rs.blocked)) != len(rs.blocked):
        errs.append("duplicate blocked cells")
    if len(rs.blocked) > n - 4:
        errs.append("too many blocked cells")
    if rs.win_type not in WIN_TYPES:
        errs.append(f"unknown win_type {rs.win_type!r}")
    if rs.mode not in MODES:
        errs.append(f"unknown mode {rs.mode!r}")
    if rs.initial not in INITIALS:
        errs.append(f"unknown initial {rs.initial!r}")
    if rs.capture is not None and rs.capture not in CAPTURES:
        errs.append(f"unknown capture {rs.capture!r}")
    if rs.placement is not None and rs.placement not in PLACEMENTS:
        errs.append(f"unknown placement {rs.placement!r}")
    if rs.movement is not None and rs.movement not in MOVEMENTS:
        errs.append(f"unknown movement {rs.movement!r}")
    if any(d not in DIRECTIONS for d in rs.directions):
        errs.append(f"unknown direction in {rs.directions!r}")
    if errs:
        return errs

    # action repertoire consistency
    if rs.mode == "place":
        if rs.placement is None:
            errs.append("mode=place needs a placement rule")
        if rs.movement is not None:
            errs.append("mode=place cannot use movement")
    elif rs.mode == "move":
        if rs.movement is None:
            errs.append("mode=move needs a movement rule")
        if rs.placement is not None:
            errs.append("mode=move cannot use placement")
    else:
        if rs.placement is None or rs.movement is None:
            errs.append(f"mode={rs.mode} needs both placement and movement")
    if rs.mode == "place" and rs.initial != "none":
        errs.append("mode=place requires initial=none")
    if rs.mode == "move" and rs.initial == "none":
        errs.append("mode=move needs initial stones")
    if rs.capture == "replacement" and rs.placement == "gravity" and rs.placement is not None and rs.mode != "move":
        errs.append("replacement capture is not supported together with gravity placement")

    # objective consistency
    unblocked = n - len(rs.blocked)
    if rs.win_type == "line":
        if not rs.directions:
            errs.append("line objective needs at least one direction")
        if rs.k < 3:
            errs.append("line k must be >= 3")
        if rs.k > max(w, h):
            errs.append("line k larger than the board")
        if not errs and not line_window_masks(rs):
            errs.append("no unblocked line window exists")
    elif rs.win_type == "group":
        if rs.k < 3:
            errs.append("group k must be >= 3")
        if rs.k > unblocked:
            errs.append("group k larger than available cells")
        if rs.k <= unblocked and not any(len(c) >= rs.k for c in group_components(rs)):
            errs.append("no connected group of size k can exist")
    elif rs.win_type == "majority":
        if rs.k != 0 or rs.directions:
            errs.append("majority objective should have k=0 and no directions")

    # initial setup
    if rs.initial == "corners":
        if 0 in rs.blocked or (n - 1) in rs.blocked:
            errs.append("initial corners are blocked")
    if rs.initial == "checker":
        p0, p1 = initial_bitboards(rs)
        if p0 == 0 or p1 == 0:
            errs.append("checker setup gives a player no stones")
    if rs.initial in ("corners", "checker") and not errs:
        p0, p1 = initial_bitboards(rs)
        if rs.win_type == "line":
            masks = line_window_masks(rs)
            if has_line(p0, masks) or has_line(p1, masks):
                errs.append("initial setup already contains a winning line")
        elif rs.win_type == "group":
            if has_group(p0, rs.k, w, h, rs.group_diagonal) or has_group(p1, rs.k, w, h, rs.group_diagonal):
                errs.append("initial setup already contains a winning group")

    # pie rule
    if rs.pie_rule:
        if rs.initial != "none":
            errs.append("pie rule requires initial=none")
        if rs.placement is None or rs.mode == "move":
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
