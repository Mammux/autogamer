"""Validation: cheap structural checks and random-playout sanity filters."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from autogamer.rules.geometry import (
    group_components,
    has_connection,
    has_group,
    has_line,
    initial_bitboards,
    line_window_masks,
)
from autogamer.rules.expr import validate_expr
from .schema import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    KO_RULES,
    MAX_CELLS,
    MAX_SIZE,
    MIN_SIZE,
    MODES,
    MOVEMENTS,
    PATTERN_CAPTURES,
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
    elif spec.win_type == "connect":
        blocked = set(rs.blocked)
        top = any(c not in blocked for c in range(w))
        bottom = any((h - 1) * w + x not in blocked for x in range(w))
        left = any(y * w not in blocked for y in range(h))
        right = any(y * w + (w - 1) not in blocked for y in range(h))
        if not (top and bottom and left and right):
            errs.append(f"{label}: connect objective needs open cells on all four edges")
    elif spec.win_type == "expr":
        if spec.expr is None:
            errs.append(f"{label}: expr objective needs an expression")
        else:
            for e in validate_expr(spec.expr):
                errs.append(f"{label}: invalid expr: {e}")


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

    if rs.mode == "go":
        if rs.ko_rule not in KO_RULES:
            errs.append(f"unknown ko_rule {rs.ko_rule!r}")
        if not math.isfinite(rs.komi):
            errs.append("komi must be finite")
        if not (1 <= rs.passes_to_end <= 10):
            errs.append("passes_to_end must be between 1 and 10")
        if not (n <= rs.max_turns <= 8 * n):
            errs.append(f"max_turns {rs.max_turns} should be between {n} and {8 * n}")
        if rs.win_type not in ("area", "line", "group", "majority"):
            errs.append(f"unknown Go objective {rs.win_type!r}")
        elif rs.win_type in ("line", "group"):
            obj_spec = PlayerRules(
                win_type=rs.win_type,
                k=rs.k,
                directions=rs.directions,
                group_diagonal=rs.group_diagonal,
            )
            _eventual_windows_errs(rs, "Go", obj_spec, errs)
        return errs

    if rs.mode == "pieces" or rs.pieces:
        if not rs.pieces:
            errs.append("mode=pieces needs at least one piece definition")
        if rs.mode != "pieces":
            errs.append("piece rulesets require mode=pieces")
        if rs.win_type not in ("royal", "line", "group", "majority", "connect", "expr"):
            errs.append(f"unknown piece objective {rs.win_type!r}")
        if rs.expr is not None and rs.win_type != "expr":
            errs.append("expr field is only valid with win_type=expr")
        if rs.win_type == "expr":
            if rs.expr is None:
                errs.append("expr objective needs an expression")
            else:
                for e in validate_expr(rs.expr):
                    errs.append(f"piece: invalid expr: {e}")
        if rs.pie_rule:
            errs.append("pie rule is not supported for piece rulesets")
        if rs.repetition_limit is not None:
            errs.append("piece rulesets only draw by max_turns; repetition_limit must be None")
        obj_spec = PlayerRules(
            win_type=rs.win_type,
            k=rs.k,
            directions=rs.directions,
            group_diagonal=rs.group_diagonal,
            expr=rs.expr,
        )
        if rs.win_type in ("line", "group", "connect", "expr"):
            _eventual_windows_errs(rs, "piece", obj_spec, errs)
        ids: list[str] = []
        royal_ids: set[str] = set()
        for piece in rs.pieces:
            if not piece.id or len(piece.id) > 4 or any(ch.isspace() for ch in piece.id):
                errs.append(f"invalid piece id {piece.id!r}")
            if piece.id in ids:
                errs.append(f"duplicate piece id {piece.id!r}")
            ids.append(piece.id)
            if piece.royal:
                royal_ids.add(piece.id)
            if not piece.moves:
                errs.append(f"piece {piece.id!r} needs at least one move pattern")
            for pat in piece.moves:
                if pat.capture not in PATTERN_CAPTURES:
                    errs.append(f"piece {piece.id!r}: unknown pattern capture {pat.capture!r}")
                if not pat.steps and not pat.rays:
                    errs.append(f"piece {piece.id!r}: pattern needs steps or rays")
                if pat.max_range is not None and pat.max_range < 1:
                    errs.append(f"piece {piece.id!r}: max_range must be >= 1")
                for dx, dy in pat.steps:
                    if dx == 0 and dy == 0:
                        errs.append(f"piece {piece.id!r}: zero step offset")
                    if abs(dx) >= max(w, h) or abs(dy) >= max(w, h):
                        errs.append(f"piece {piece.id!r}: step offset out of range")
                for dx, dy in pat.rays:
                    if dx == 0 and dy == 0:
                        errs.append(f"piece {piece.id!r}: zero ray direction")
                    elif abs(dx) > 1 or abs(dy) > 1:
                        errs.append(f"piece {piece.id!r}: ray directions must be unit vectors")
        if rs.win_type == "royal" and not royal_ids:
            errs.append("royal objective needs at least one royal piece definition")
        seen_cells: set[int] = set()
        royal_counts = [0, 0]
        init_masks = [0, 0]
        id_to_piece = {p.id: p for p in rs.pieces}
        for pl, cell, pid in rs.initial_pieces:
            if pl not in (0, 1):
                errs.append(f"initial piece has invalid player {pl}")
                continue
            init_masks[pl] |= 1 << cell
            if not (0 <= cell < n):
                errs.append("initial piece cell out of range")
                continue
            if cell in rs.blocked:
                errs.append("initial piece sits on a blocked cell")
            if cell in seen_cells:
                errs.append("two initial pieces share a cell")
            seen_cells.add(cell)
            piece = id_to_piece.get(pid)
            if piece is None:
                errs.append(f"initial piece references unknown piece {pid!r}")
            elif piece.royal:
                royal_counts[pl] += 1
        if rs.win_type == "royal" or rs.royal_check:
            if royal_counts[0] != 1:
                errs.append("player X needs exactly one royal piece in the initial layout")
            if royal_counts[1] != 1:
                errs.append("player O needs exactly one royal piece in the initial layout")
        if rs.royal_check and not royal_ids:
            errs.append("royal_check requires royal piece definitions")
        if not errs:
            if rs.win_type == "line":
                masks = line_window_masks(rs, obj_spec)
                if has_line(init_masks[0], masks) or has_line(init_masks[1], masks):
                    errs.append("initial piece layout already contains a winning line")
            elif rs.win_type == "group":
                if has_group(init_masks[0], rs.k, w, h, rs.group_diagonal) or has_group(
                    init_masks[1], rs.k, w, h, rs.group_diagonal
                ):
                    errs.append("initial piece layout already contains a winning group")
            elif rs.win_type == "connect":
                if has_connection(init_masks[0], w, h, 0) or has_connection(init_masks[1], w, h, 1):
                    errs.append("initial piece layout already connects the edges")
        if not (n <= rs.max_turns <= 4 * n):
            errs.append(f"max_turns {rs.max_turns} should be between {n} and {4 * n}")
        return errs

    if rs.repetition_limit is not None and not (1 <= rs.repetition_limit <= 1000):
        errs.append("repetition_limit must be None or between 1 and 1000")

    spec0 = effective_player_rules(rs, 0)
    spec1 = effective_player_rules(rs, 1)
    specs = (("X", spec0), ("O", spec1))
    for label, spec in specs:
        if spec.win_type not in WIN_TYPES:
            errs.append(f"{label}: unknown win_type {spec.win_type!r}")
        if spec.expr is not None and spec.win_type != "expr":
            errs.append(f"{label}: expr is only valid with win_type=expr")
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
    if spec0.win_type in ("royal", "area") or spec1.win_type in ("royal", "area"):
        errs.append("win_type=royal/area requires a piece or go ruleset")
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
            elif spec.win_type == "connect":
                if has_connection(board, w, h, idx):
                    errs.append(f"{label}: initial setup already connects the edges")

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
    from .importer import program_from_ruleset

    compiled = compile_rules(program_from_ruleset(rs))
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
    from .importer import program_from_ruleset

    errors = structural_errors(rs)
    if errors:
        return False, errors, {}
    rs = normalize(rs)
    compiled = compile_rules(program_from_ruleset(rs))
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
    if stats["mean_length"] < 2.0:
        return False, ["games end almost immediately"], stats
    special_mode = getattr(compiled, "piece_mode", False) or getattr(compiled, "mode", "") == "go"
    if not special_mode:
        if stats["hit_limit_rate"] >= 0.8:
            return False, ["most random playouts run to the limit without finishing"], stats
        if stats["draw_rate"] >= 1.0 and stats["mean_length"] >= 0.7 * compiled.max_turns:
            return False, ["random playouts always draw at great length"], stats
    return True, [], stats
