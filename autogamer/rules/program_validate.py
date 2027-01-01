"""Structural and playout validation for canonical rule programs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .expr import canonical_expr, call, const, not_, validate_expr, var
from .geometry import (
    BoardTopology,
    HEX_AXES,
    group_components_wh,
    has_connection,
    has_connection_cells,
    has_group,
    has_group_adj,
    has_line,
    line_window_masks_wh,
)
from .program import canonical_program, validate_program
from .constants import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    KO_RULES,
    MAX_CELLS,
    MAX_CLASSIC_SIZE,
    MAX_SIZE,
    MIN_SIZE,
    MODES,
    MOVEMENTS,
    PATTERN_CAPTURES,
    PLACEMENTS,
    WIN_TYPES,
)

SUPPORTED_EFFECTS = {
    "replace_destination_piece",
    "remove_bracketed_run",
    "flip_bracketed_run",
    "remove_zero_liberty_opponent_groups",
    "remove_own_zero_liberty_group",
    "forbid_repeated_position",
    "increment_pass_counter",
    "swap_sides",
    "unlock_movement_when_no_placement",
    "remove_destination_opponent_piece",
    "royal_capture_wins",
    "forbid_action",
    "declare_mover_win",
    "promote_moved_piece",
    "advance_phase",
}


def _initial_bits(w: int, h: int, blocked: set[int], initial: str) -> tuple[int, int]:
    p0 = p1 = 0
    if initial == "corners":
        p0 |= 1 << 0
        p1 |= 1 << (w * h - 1)
    elif initial == "checker":
        for c in range(w * h):
            if c in blocked:
                continue
            x, y = c % w, c // w
            if (x + y) % 2 == 0:
                p0 |= 1 << c
            else:
                p1 |= 1 << c
    return p0, p1


def _player_values(players: list[dict[str, Any]], i: int) -> dict[str, Any]:
    return players[i] if i < len(players) else {}


def _goal_met(spec: dict[str, Any], board: int) -> bool:
    cells = [int(c) for c in (spec.get("goal_cells") or [])]
    if not cells:
        return False
    owned = sum(1 for c in cells if int(board) & (1 << c))
    mode = str(spec.get("goal_mode", "all"))
    if mode == "all":
        return owned == len(cells)
    if mode == "any":
        return owned > 0
    if mode == "at_least":
        return owned >= int(spec.get("k", 1))
    return False


def _objective_errors(
    label: str,
    spec: dict[str, Any],
    w: int,
    h: int,
    blocked: set[int],
    errs: list[str],
    topo: Any = None,
    player: int = 0,
) -> None:
    wt = spec.get("win_type")
    n = w * h
    unblocked = n - len(blocked)
    topo_name = getattr(topo, "topology", "square") if topo is not None else "square"
    if wt == "line":
        k = int(spec.get("k", 3))
        if topo_name == "graph":
            # Graph lines are simple paths along explicit edges (directions ignored).
            if k < 3:
                errs.append(f"{label}: line k must be >= 3")
            if k > 4:
                errs.append(f"{label}: graph line k must be <= 4")
            if k > unblocked:
                errs.append(f"{label}: line k larger than available cells")
            masks = (
                topo.line_window_masks(k, ())
                if topo is not None and 3 <= k <= min(4, unblocked)
                else ()
            )
            if 3 <= k <= min(4, unblocked) and not masks:
                errs.append(f"{label}: no unblocked graph line path exists")
            return
        dirs = tuple(spec.get("directions") or ())
        allowed = set(HEX_AXES) if topo_name == "hex" else set(DIRECTIONS)
        if not dirs:
            errs.append(f"{label}: line objective needs at least one direction")
        bad_dirs = [d for d in dirs if d not in allowed]
        if bad_dirs:
            errs.append(f"{label}: invalid directions {bad_dirs!r} for {topo_name} topology")
        if k < 3:
            errs.append(f"{label}: line k must be >= 3")
        if k > max(w, h):
            errs.append(f"{label}: line k larger than the board")
        masks = (
            topo.line_window_masks(k, dirs)
            if topo is not None and not bad_dirs
            else line_window_masks_wh(w, h, blocked, k, dirs) if topo_name == "square" else ()
        )
        if not bad_dirs and not masks:
            errs.append(f"{label}: no unblocked line window exists")
    elif wt == "group":
        k = int(spec.get("k", 3))
        if k < 3:
            errs.append(f"{label}: group k must be >= 3")
        if k > unblocked:
            errs.append(f"{label}: group k larger than available cells")
        if k <= unblocked:
            diag = bool(spec.get("group_diagonal", False))
            if topo is not None:
                nbrs = topo.king_neighbors if diag and topo_name == "square" else topo.neighbors
                seen: set[int] = set()
                largest = 0
                for c in range(n):
                    if c in blocked or c in seen:
                        continue
                    stack = [c]
                    seen.add(c)
                    size = 0
                    while stack:
                        cur = stack.pop()
                        size += 1
                        for nb in nbrs[cur]:
                            if nb not in blocked and nb not in seen:
                                seen.add(nb)
                                stack.append(nb)
                    largest = max(largest, size)
                if largest < k:
                    errs.append(f"{label}: no connected group of size k can exist")
            elif not any(len(c) >= k for c in group_components_wh(w, h, blocked, diag)):
                errs.append(f"{label}: no connected group of size k can exist")
    elif wt == "connect":
        has_custom = spec.get("connect_from") is not None or spec.get("connect_to") is not None
        if has_custom:
            for key in ("connect_from", "connect_to"):
                cells_c = spec.get(key)
                if cells_c is None:
                    continue
                if not isinstance(cells_c, (list, tuple)) or not cells_c:
                    errs.append(f"{label}: {key} must be a non-empty cell list")
                    continue
                if len(set(int(c) for c in cells_c)) != len(cells_c):
                    errs.append(f"{label}: duplicate cells in {key}")
                for c in cells_c:
                    ci = int(c)
                    if not (0 <= ci < n):
                        errs.append(f"{label}: {key} cell {ci} out of range")
                    elif ci in blocked:
                        errs.append(f"{label}: {key} cell {ci} is blocked")
        elif topo_name == "graph":
            errs.append(
                f"{label}: graph connect objective needs explicit connect_from and connect_to cells"
            )
        else:
            top = any(c not in blocked for c in range(w))
            bottom = any((h - 1) * w + x not in blocked for x in range(w))
            left = any(y * w not in blocked for y in range(h))
            right = any(y * w + (w - 1) not in blocked for y in range(h))
            if not (top and bottom and left and right):
                errs.append(f"{label}: connect objective needs open cells on all four edges")
    elif wt == "goal":
        cells = spec.get("goal_cells")
        mode = str(spec.get("goal_mode", "all"))
        if not isinstance(cells, list) or not cells:
            errs.append(f"{label}: goal objective needs non-empty goal_cells")
        else:
            seen_cells: set[int] = set()
            for c in cells:
                try:
                    ci = int(c)
                except (TypeError, ValueError):
                    errs.append(f"{label}: goal cell must be an integer")
                    continue
                if not (0 <= ci < n):
                    errs.append(f"{label}: goal cell {ci} out of range")
                if ci in blocked:
                    errs.append(f"{label}: goal cell {ci} is blocked")
                if ci in seen_cells:
                    errs.append(f"{label}: duplicate goal cell {ci}")
                seen_cells.add(ci)
        if mode not in ("all", "any", "at_least"):
            errs.append(f"{label}: unknown goal_mode {mode!r}")
        k = int(spec.get("k", 0))
        if mode == "at_least":
            if not (1 <= k <= len(cells or [])):
                errs.append(f"{label}: goal at_least k must be between 1 and len(goal_cells)")
        elif k != 0:
            errs.append(f"{label}: goal k is only valid with goal_mode=at_least")
    elif wt == "expr":
        expr = spec.get("expr")
        if expr is None:
            errs.append(f"{label}: expr objective needs an expression")
        else:
            for e in validate_expr(expr):
                errs.append(f"{label}: invalid expr: {e}")
    elif wt == "majority":
        if int(spec.get("k", 0)) != 0 or spec.get("directions") or spec.get("group_diagonal"):
            errs.append(f"{label}: majority objective should have k=0 and no directions")
    elif wt == "territory":
        if int(spec.get("k", 0)) != 0 or spec.get("directions") or spec.get("group_diagonal"):
            errs.append(f"{label}: territory objective should have k=0 and no directions")


def _regions_errors(
    setup: dict[str, Any], w: int, h: int, blocked: set[int]
) -> list[str]:
    errs: list[str] = []
    if "regions" not in setup:
        return errs
    regions = setup.get("regions")
    n = w * h
    if not isinstance(regions, list):
        return ["regions must be a list of cell lists"]
    if not regions:
        errs.append("regions must not be empty when present")
        return errs
    if len(regions) > 8:
        errs.append("at most 8 regions are supported")
    seen: set[int] = set()
    for ri, region in enumerate(regions):
        if not isinstance(region, list) or not region:
            errs.append(f"region {ri} must be a non-empty cell list")
            continue
        for c in region:
            try:
                ci = int(c)
            except (TypeError, ValueError):
                errs.append(f"region {ri} cell must be an integer")
                continue
            if not (0 <= ci < n):
                errs.append(f"region {ri} cell {ci} out of range")
            if ci in blocked:
                errs.append(f"region {ri} cell {ci} is blocked")
            if ci in seen:
                errs.append(f"regions overlap at cell {ci}")
            seen.add(ci)
    return errs


def structural_program_errors(program: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    try:
        p = canonical_program(program)
    except Exception as exc:
        return [f"malformed program: {exc}"]
    errs.extend(validate_program(p))
    if p.get("schema") != "autogamer.rule-ir":
        return errs
    board = p.get("board") or {}
    setup = p.get("setup") or {}
    players = p.get("players") or []
    w = board.get("width")
    h = board.get("height")
    if not isinstance(w, int) or not isinstance(h, int) or not (
        MIN_SIZE <= w <= MAX_SIZE and MIN_SIZE <= h <= MAX_SIZE
    ):
        return errs + [f"board size {w}x{h} outside {MIN_SIZE}..{MAX_SIZE}"]
    n = w * h
    if n > MAX_CELLS:
        errs.append(f"board has {n} cells; max is {MAX_CELLS}")
    blocked_tuple = tuple(int(c) for c in board.get("blocked", []))
    blocked = set(blocked_tuple)
    if any(c < 0 or c >= n for c in blocked_tuple):
        errs.append("blocked cell out of range")
    if len(blocked) != len(blocked_tuple):
        errs.append("duplicate blocked cells")
    if len(blocked) > n - 4:
        errs.append("too many blocked cells")
    topology = str(board.get("topology", "square") or "square").lower()
    if topology not in ("square", "hex", "graph"):
        errs.append(f"unknown topology {topology!r}")
        topology = "square"
    raw_edges = board.get("edges") or []
    edges: list[tuple[int, int]] = []
    if topology == "graph":
        if not isinstance(raw_edges, list) or len(raw_edges) < 1:
            errs.append("graph topology needs a non-empty list of edges")
        else:
            seen_edges: set[tuple[int, int]] = set()
            deg = [0] * n
            for edge in raw_edges:
                if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                    errs.append("graph edges must be [a, b] cell pairs")
                    continue
                try:
                    a, b = int(edge[0]), int(edge[1])
                except (TypeError, ValueError):
                    errs.append("graph edge cells must be integers")
                    continue
                if not (0 <= a < n and 0 <= b < n):
                    errs.append("graph edge cell out of range")
                    continue
                if a == b:
                    errs.append("graph edge cannot be a self-loop")
                    continue
                if a in blocked or b in blocked:
                    errs.append("graph edge touches a blocked cell")
                    continue
                key_e = (min(a, b), max(a, b))
                if key_e in seen_edges:
                    errs.append(f"duplicate graph edge {list(key_e)}")
                    continue
                seen_edges.add(key_e)
                edges.append(key_e)
                deg[a] += 1
                deg[b] += 1
            open_cells = [c for c in range(n) if c not in blocked]
            for c in open_cells:
                if deg[c] == 0:
                    errs.append(f"graph cell {c} is isolated (no edges)")
            if open_cells and not errs:
                topo_check = BoardTopology(w, h, blocked, "graph", edges)
                reach = {open_cells[0]}
                stack = [open_cells[0]]
                while stack:
                    cur = stack.pop()
                    for nb in topo_check.neighbors[cur]:
                        if nb not in reach and nb not in blocked:
                            reach.add(nb)
                            stack.append(nb)
                if len(reach) != len(open_cells):
                    errs.append("graph topology must be connected")
    elif raw_edges:
        errs.append("edges are only valid with topology=graph")
    mode = str(setup.get("mode", "place"))
    initial = str(setup.get("initial", "none"))
    if mode not in MODES:
        errs.append(f"unknown mode {mode!r}")
    if initial not in INITIALS:
        errs.append(f"unknown initial {initial!r}")
    if len(players) != 2:
        errs.append("program needs exactly two player specifications")
    errs.extend(_regions_errors(setup, w, h, blocked))
    if errs:
        return errs
    topo = BoardTopology(w, h, blocked, topology, edges)
    if topology != "square":
        if mode == "pieces" or setup.get("pieces"):
            if topology != "hex":
                errs.append("piece mode is only supported on square/hex boards")
        if initial != "none" and topology != "graph":
            errs.append("initial setups are only supported on square/graph boards")
    s0 = _player_values(players, 0)
    s1 = _player_values(players, 1)
    if any(spec.get("win_type") == "territory" for spec in (s0, s1)) and not setup.get("regions"):
        errs.append("territory objective needs non-empty setup.regions")
    max_turns = int(setup.get("max_turns", 2 * n))
    action_points = int(setup.get("action_points", 1) or 1)
    if action_points < 1 or action_points > 4:
        errs.append("action_points must be between 1 and 4")
    if action_points > 1:
        if mode == "go":
            errs.append("action_points is not supported in Go mode")
        if mode == "place_then_move":
            errs.append("action_points is not supported with place_then_move")
        if mode == "tempo":
            errs.append("action_points is not supported with tempo mode")
        if setup.get("pie_rule"):
            errs.append("pie_rule cannot be combined with action_points")
        if mode not in ("place", "move", "both", "pieces"):
            errs.append(f"action_points is not supported with mode {mode!r}")
    phases = setup.get("phases")
    if phases is not None:
        if mode == "go":
            errs.append("phases are not supported in Go mode")
        if mode == "tempo":
            errs.append("phases are not supported in tempo mode")
        if not isinstance(phases, list) or not (2 <= len(phases) <= 4):
            errs.append("phases must be a list of 2..4 phase definitions")
        else:
            for pi, pdef in enumerate(phases):
                if not isinstance(pdef, dict):
                    errs.append(f"phase {pi} must be an object")
                    continue
                adv = pdef.get("advance")
                if pi == len(phases) - 1:
                    if adv:
                        errs.append("last phase must not have an advance condition")
                    continue
                if not isinstance(adv, dict) or not adv:
                    errs.append(f"phase {pi} needs an advance condition")
                    continue
                if set(adv) - {"after_plies", "on_capture", "when"}:
                    errs.append(f"phase {pi}: unknown advance fields")
                has_any = False
                if adv.get("after_plies") is not None:
                    has_any = True
                    try:
                        ap = int(adv["after_plies"])
                    except (TypeError, ValueError):
                        ap = 0
                    if not (1 <= ap <= 200):
                        errs.append(f"phase {pi}: after_plies must be between 1 and 200")
                if adv.get("on_capture"):
                    has_any = True
                if adv.get("when") is not None:
                    has_any = True
                    for e in validate_expr(adv["when"]):
                        errs.append(f"phase {pi} when: {e}")
                if not has_any:
                    errs.append(f"phase {pi}: advance has no trigger condition")
    s0_pre = players[0] if len(players) > 0 else {}
    s1_pre = players[1] if len(players) > 1 else {}
    any_phase_objs = bool(s0_pre.get("phase_objectives") or s1_pre.get("phase_objectives"))
    if any_phase_objs:
        if not phases:
            errs.append("phase_objectives requires setup.phases")
        else:
            for label, spec in (("X", s0_pre), ("O", s1_pre)):
                po = spec.get("phase_objectives")
                if not isinstance(po, list) or len(po) != len(phases):
                    errs.append(f"{label}: phase_objectives must match the number of phases")
                    continue
                for pi, pspec in enumerate(po):
                    if not isinstance(pspec, dict):
                        errs.append(f"{label}: phase_objectives[{pi}] must be an object")
                        continue
                    pwt = pspec.get("win_type")
                    if pwt not in ("line", "group", "connect", "expr", "goal", "royal"):
                        errs.append(f"{label}: phase_objectives[{pi}] unsupported win_type {pwt!r}")
                    elif pwt != "royal":
                        _objective_errors(
                            f"{label}.phase[{pi}]", pspec, w, h, blocked, errs,
                            topo=topo, player=0 if label == "X" else 1,
                        )
    if phases and not any_phase_objs:
        errs.append("setup.phases requires phase_objectives for both players")

    # validate trigger/effect/objective/legality/scoring expressions
    for key in ("objectives", "legality", "triggers", "scoring"):
        for i, entry in enumerate(p.get(key) or []):
            for field in ("when", "value"):
                if entry.get(field) is not None:
                    for e in validate_expr(entry[field]):
                        errs.append(f"{key}[{i}].{field}: {e}")
    triggers = p.get("triggers") or []
    seen_ids: set[str] = set()
    for i, t in enumerate(triggers):
        tid = str(t.get("id", ""))
        if not tid:
            errs.append(f"trigger {i} needs an id")
        elif tid in seen_ids:
            errs.append(f"duplicate trigger id {tid!r}")
        seen_ids.add(tid)
        if not t.get("event"):
            errs.append(f"trigger {tid!r} needs an event")
        when = t.get("when")
        if tid == "royal_safety":
            expected = canonical_expr(not_(call("royal_attacked", var("player"))))
            if canonical_expr(when) != expected:
                errs.append(f"trigger {tid!r} has unsupported condition")
        elif tid == "checkmate":
            expected = canonical_expr(
                call(
                    "and",
                    call("royal_attacked", var("opponent")),
                    not_(call("has_legal_move", var("opponent"))),
                )
            )
            if canonical_expr(when) != expected:
                errs.append(f"trigger {tid!r} has unsupported condition")
        elif when is not None and canonical_expr(when) != {"op": "const", "value": True}:
            has_phase_eff = any(
                isinstance(e, dict) and e.get("effect") == "advance_phase"
                for e in (t.get("effects") or [])
            )
            if not has_phase_eff:
                errs.append(f"trigger {tid!r}: unsupported condition")
        effects = t.get("effects")
        if not isinstance(effects, list) or not effects:
            errs.append(f"trigger {tid!r} needs at least one effect")
            continue
        for eff in effects:
            name = eff.get("effect") if isinstance(eff, dict) else None
            if name not in SUPPORTED_EFFECTS:
                errs.append(f"trigger {tid!r}: unsupported effect {name!r}")
            if name == "advance_phase":
                try:
                    fr = int(eff.get("from", 0))
                    to = int(eff.get("to", fr + 1))
                    if not (0 <= fr < 8 and to == fr + 1):
                        errs.append(f"trigger {tid!r}: invalid advance_phase transition")
                    ap = eff.get("after_plies")
                    if ap is not None and (int(ap) < 1 or int(ap) > 200):
                        errs.append(f"trigger {tid!r}: after_plies out of range")
                except (TypeError, ValueError):
                    errs.append(f"trigger {tid!r}: invalid advance_phase parameters")
            if name == "forbid_repeated_position":
                if eff.get("rule") not in KO_RULES:
                    errs.append(f"trigger {tid!r}: unknown ko_rule {eff.get('rule')!r}")
            if name == "increment_pass_counter":
                val = eff.get("passes_to_end")
                if not isinstance(val, int) or not (1 <= val <= 10):
                    errs.append(f"trigger {tid!r}: passes_to_end out of range")
    actions = p.get("actions") or []
    allowed_action_kinds = {"place", "move", "swap", "pass", "drop"}
    for i, a in enumerate(actions):
        if not isinstance(a, dict):
            errs.append(f"actions[{i}]: must be an object")
        elif a.get("kind") not in allowed_action_kinds:
            errs.append(f"actions[{i}]: unknown action kind {a.get('kind')!r}")
    for i, l in enumerate(p.get("legality") or []):
        if l.get("id") != "royal_safety":
            errs.append(f"legality[{i}]: unsupported legality condition {l.get('id')!r}")
        else:
            expected = canonical_expr(not_(call("royal_attacked", var("player"))))
            if canonical_expr(l.get("when")) != expected:
                errs.append(f"legality[{i}]: unsupported royal_safety condition")
    term = p.get("termination") or {}
    allowed_term = {
        "ply_limit": {"draw", "score"},
        "passes_end": {"score", "draw"},
        "no_actions": {"mover_wins", "draw", "score", "full_draw_else_mover_wins"},
        "full_board": {"none", "draw", "score"},
        "repetition": {"none", "draw", "score"},
    }
    for k, val in term.items():
        if k not in allowed_term:
            errs.append(f"termination: unknown key {k!r}")
        elif val not in allowed_term[k]:
            errs.append(f"termination: invalid value {val!r} for {k!r}")
    if isinstance(setup.get("reserve"), dict):
        res = setup["reserve"]
        if set(res) - {"initial", "capture_to_reserve", "piece"}:
            errs.append("reserve has unknown fields")
        rinit = res.get("initial")
        rvals: list[int] = []
        if not isinstance(rinit, list) or len(rinit) != 2:
            errs.append("reserve.initial must be a two-element integer list")
        else:
            for rv in rinit:
                try:
                    ival = int(rv)
                except (TypeError, ValueError):
                    errs.append("reserve.initial counts must be integers")
                    continue
                if not (0 <= ival <= 20):
                    errs.append("reserve.initial counts must be between 0 and 20")
                rvals.append(ival)
        if not isinstance(res.get("capture_to_reserve", False), bool):
            errs.append("reserve.capture_to_reserve must be a boolean")
        if mode == "go":
            errs.append("reserve is not supported in Go mode")
        elif mode == "pieces":
            rp = res.get("piece")
            piece_ids_early = {str(pc.get("id", "")) for pc in (setup.get("pieces") or [])}
            if rp is None or str(rp) not in piece_ids_early:
                errs.append("piece reserve needs reserve.piece matching a defined piece id")
            if action_points > 1:
                errs.append("reserve is not supported with piece action_points")
            if setup.get("royal_check"):
                errs.append("royal_check is not supported with reserve")
        else:
            if mode not in ("move", "both"):
                errs.append("classic reserve requires mode=move or mode=both")
            if any(spec.get("placement") is not None for spec in (s0_pre, s1_pre)):
                errs.append("classic reserve requires placement=None")
            if any(spec.get("movement") is None for spec in (s0_pre, s1_pre)):
                errs.append("classic reserve requires a movement rule")
            if initial == "none":
                errs.append("classic reserve requires an initial setup")
            if action_points > 1:
                errs.append("reserve is not supported with action_points")
            if setup.get("pie_rule"):
                errs.append("reserve is not supported with pie_rule")
            if phases:
                errs.append("reserve is not supported with phases")
    elif "reserve" in setup:
        errs.append("reserve must be an object")
    if "chain_capture" in setup:
        if not isinstance(setup.get("chain_capture"), bool):
            errs.append("chain_capture must be a boolean")
        elif setup.get("chain_capture"):
            if mode not in ("move", "both"):
                errs.append("chain_capture requires classic mode=move or mode=both")
            if mode in ("go", "pieces"):
                errs.append("chain_capture is only supported in classic mode")
            if any(spec.get("movement") is None or spec.get("capture") is None for spec in (s0_pre, s1_pre)):
                errs.append("chain_capture requires movement and capture for both players")
            if action_points > 1:
                errs.append("chain_capture is not supported with action_points")
            if setup.get("pie_rule"):
                errs.append("chain_capture is not supported with pie_rule")
            if isinstance(setup.get("reserve"), dict):
                errs.append("chain_capture is not supported with reserve")
            if phases:
                errs.append("chain_capture is not supported with phases")
    if errs:
        return errs

    if mode == "go":
        if setup.get("ko_rule") not in KO_RULES:
            errs.append(f"unknown ko_rule {setup.get('ko_rule')!r}")
        if not math.isfinite(float(setup.get("komi", 0.0))):
            errs.append("komi must be finite")
        if not (1 <= int(setup.get("passes_to_end", 2)) <= 10):
            errs.append("passes_to_end must be between 1 and 10")
        if not (n <= max_turns <= 8 * n):
            errs.append(f"max_turns {max_turns} should be between {n} and {8 * n}")
        if s0.get("win_type") not in ("area", "line", "group", "majority", "territory"):
            errs.append(f"unknown Go objective {s0.get('win_type')!r}")
        elif s0.get("win_type") in ("line", "group"):
            _objective_errors("Go", s0, w, h, blocked, errs, topo=topo, player=0)
        if bool(s0.get("misere")) or bool(s1.get("misere")):
            errs.append(
                "misere Go objectives are not supported: passing is always legal, "
                "so a player can force a degenerate low-score outcome without contending"
            )
        return errs

    if mode == "pieces" or setup.get("pieces"):
        if not setup.get("pieces"):
            errs.append("mode=pieces needs at least one piece definition")
        if mode != "pieces":
            errs.append("piece rulesets require mode=pieces")
        allowed_piece_wins = ("royal", "line", "group", "majority", "connect", "expr", "goal", "territory")
        if s0.get("win_type") not in allowed_piece_wins:
            errs.append(f"unknown piece objective {s0.get('win_type')!r}")
        if setup.get("pie_rule"):
            errs.append("pie rule is not supported for piece rulesets")
        if setup.get("repetition_limit") is not None:
            errs.append("piece rulesets only draw by max_turns; repetition_limit must be None")
        if s0.get("expr") is not None and s0.get("win_type") != "expr":
            errs.append("expr field is only valid with win_type=expr")
        if s0.get("win_type") in ("line", "group", "connect", "expr", "goal", "territory"):
            _objective_errors("piece", s0, w, h, blocked, errs, topo=topo, player=0)
        ids: list[str] = []
        royal_ids: set[str] = set()
        pieces = setup.get("pieces") or []
        for piece in pieces:
            pid = str(piece.get("id", ""))
            if not pid or len(pid) > 4 or any(ch.isspace() for ch in pid):
                errs.append(f"invalid piece id {pid!r}")
            if pid in ids:
                errs.append(f"duplicate piece id {pid!r}")
            ids.append(pid)
            if piece.get("royal"):
                royal_ids.add(pid)
            if "cooldown" in piece:
                try:
                    cd = int(piece.get("cooldown"))
                except (TypeError, ValueError):
                    cd = 0
                if not (1 <= cd <= 10):
                    errs.append(f"piece {pid!r}: cooldown must be between 1 and 10")
            if "max_uses" in piece:
                try:
                    mu = int(piece.get("max_uses"))
                except (TypeError, ValueError):
                    mu = 0
                if not (1 <= mu <= 100):
                    errs.append(f"piece {pid!r}: max_uses must be between 1 and 100")
            moves = piece.get("moves") or []
            if not moves:
                errs.append(f"piece {pid!r} needs at least one move pattern")
            for pat in moves:
                if pat.get("capture", "any") not in PATTERN_CAPTURES:
                    errs.append(f"piece {pid!r}: unknown pattern capture {pat.get('capture')!r}")
                disp = str(pat.get("displacement", "none") or "none")
                if disp not in ("none", "push", "swap"):
                    errs.append(f"piece {pid!r}: unknown displacement {disp!r}")
                elif disp != "none" and pat.get("capture", "any") == "empty":
                    errs.append(f"piece {pid!r}: displacement requires capture any/capture")
                steps = pat.get("steps") or []
                rays = pat.get("rays") or []
                if disp == "push":
                    for dx, dy in list(steps) + list(rays):
                        ddx, ddy = int(dx), int(dy)
                        if topology == "hex":
                            straight = ddx == 0 or ddy == 0 or ddx == -ddy
                        else:
                            straight = ddx == 0 or ddy == 0 or abs(ddx) == abs(ddy)
                        if not straight:
                            errs.append(
                                f"piece {pid!r}: push patterns need straight-line steps/rays"
                            )
                            break
                if not steps and not rays:
                    errs.append(f"piece {pid!r}: pattern needs steps or rays")
                mr = pat.get("max_range")
                if mr is not None and int(mr) < 1:
                    errs.append(f"piece {pid!r}: max_range must be >= 1")
                hex_ray_dirs = {(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)}
                for dx, dy in steps:
                    if int(dx) == 0 and int(dy) == 0:
                        errs.append(f"piece {pid!r}: zero step offset")
                    if abs(int(dx)) >= max(w, h) or abs(int(dy)) >= max(w, h):
                        errs.append(f"piece {pid!r}: step offset out of range")
                for dx, dy in rays:
                    if int(dx) == 0 and int(dy) == 0:
                        errs.append(f"piece {pid!r}: zero ray direction")
                    elif topology == "hex":
                        if (int(dx), int(dy)) not in hex_ray_dirs:
                            errs.append(
                                f"piece {pid!r}: hex ray directions must be unit hex axes"
                            )
                    elif abs(int(dx)) > 1 or abs(int(dy)) > 1:
                        errs.append(f"piece {pid!r}: ray directions must be unit vectors")
        if s0.get("win_type") == "royal" and not royal_ids:
            errs.append("royal objective needs at least one royal piece definition")
        if setup.get("royal_check") and not royal_ids:
            errs.append("royal_check requires royal piece definitions")
        seen_cells: set[int] = set()
        royal_counts = [0, 0]
        init_masks = [0, 0]
        id_to_piece = {str(piece.get("id")): piece for piece in pieces}
        for piece in pieces:
            pid = str(piece.get("id", ""))
            target = piece.get("promotes_to")
            if target is not None:
                target_id = str(target)
                if target_id not in id_to_piece:
                    errs.append(f"piece {pid!r}: promotes_to unknown piece {target_id!r}")
                elif target_id == pid:
                    errs.append(f"piece {pid!r}: cannot promote to itself")
                elif bool(id_to_piece[target_id].get("royal")):
                    errs.append(f"piece {pid!r}: cannot promote to royal piece {target_id!r}")
            if piece.get("promotion_cells") is not None:
                if target is None:
                    errs.append(f"piece {pid!r}: promotion_cells requires promotes_to")
                pc = piece.get("promotion_cells")
                if not isinstance(pc, list) or len(pc) != 2:
                    errs.append(f"piece {pid!r}: promotion_cells must have two player lists")
                else:
                    for pl in (0, 1):
                        cells_p = pc[pl] or []
                        if not cells_p:
                            errs.append(f"piece {pid!r}: empty promotion_cells for player {pl}")
                        for c in cells_p:
                            ci = int(c)
                            if not (0 <= ci < n):
                                errs.append(f"piece {pid!r}: promotion cell {ci} out of range")
                            if ci in blocked:
                                errs.append(f"piece {pid!r}: promotion cell {ci} is blocked")
        for item in setup.get("initial_pieces") or []:
            pl, cell, pid = int(item[0]), int(item[1]), str(item[2])
            if pl not in (0, 1):
                errs.append("initial piece has invalid player")
                continue
            if not (0 <= cell < n):
                errs.append("initial piece cell out of range")
                continue
            init_masks[pl] |= 1 << cell
            if cell in blocked:
                errs.append("initial piece sits on a blocked cell")
            if cell in seen_cells:
                errs.append("two initial pieces share a cell")
            seen_cells.add(cell)
            piece = id_to_piece.get(pid)
            if piece is None:
                errs.append(f"initial piece references unknown piece {pid!r}")
            elif piece.get("royal"):
                royal_counts[pl] += 1
        if s0.get("win_type") == "royal" or setup.get("royal_check"):
            if royal_counts[0] != 1:
                errs.append("player X needs exactly one royal piece in the initial layout")
            if royal_counts[1] != 1:
                errs.append("player O needs exactly one royal piece in the initial layout")
        if not errs:
            if s0.get("win_type") == "line":
                spec0 = _objective_proxy(s0)
                masks = topo.line_window_masks(
                    int(spec0["k"]), tuple(spec0["directions"])
                ) if topology == "hex" else line_window_masks_wh(
                    w, h, blocked, int(spec0["k"]), tuple(spec0["directions"])
                )
                if has_line(init_masks[0], masks) or has_line(init_masks[1], masks):
                    errs.append("initial piece layout already contains a winning line")
            elif s0.get("win_type") == "group":
                k = int(s0.get("k", 3))
                diag = bool(s0.get("group_diagonal", False))
                if topology == "hex":
                    win_group = (
                        has_group_adj(init_masks[0], k, topo.neighbors)
                        or has_group_adj(init_masks[1], k, topo.neighbors)
                    )
                else:
                    win_group = (
                        has_group(init_masks[0], k, w, h, diag)
                        or has_group(init_masks[1], k, w, h, diag)
                    )
                if win_group:
                    errs.append("initial piece layout already contains a winning group")
            elif s0.get("win_type") == "connect":
                if topology == "hex":
                    conn = False
                    for pl_i, spec_i in ((0, s0), (1, s1)):
                        src_i, tgt_i = topo.connection_sets(pl_i, spec_i)
                        if has_connection_cells(init_masks[pl_i], src_i, tgt_i, topo.neighbors):
                            conn = True
                    win_conn = conn
                else:
                    win_conn = has_connection(init_masks[0], w, h, 0) or has_connection(init_masks[1], w, h, 1)
                if win_conn:
                    errs.append("initial piece layout already connects the edges")
            elif s0.get("win_type") == "goal":
                if _goal_met(s0, init_masks[0]) or _goal_met(s1, init_masks[1]):
                    errs.append("initial piece layout already satisfies the goal objective")
        if not (n <= max_turns <= 4 * n):
            errs.append(f"max_turns {max_turns} should be between {n} and {4 * n}")
        return errs

    rep_limit = setup.get("repetition_limit")
    if rep_limit is not None and not (1 <= int(rep_limit) <= 1000):
        errs.append("repetition_limit must be None or between 1 and 1000")
    for label, spec in (("X", s0), ("O", s1)):
        if spec.get("win_type") not in WIN_TYPES:
            errs.append(f"{label}: unknown win_type {spec.get('win_type')!r}")
        if spec.get("expr") is not None and spec.get("win_type") != "expr":
            errs.append(f"{label}: expr is only valid with win_type=expr")
        if spec.get("goal_cells") is not None and spec.get("win_type") != "goal":
            errs.append(f"{label}: goal_cells is only valid with win_type=goal")
        if spec.get("placement") is not None and spec.get("placement") not in PLACEMENTS:
            errs.append(f"{label}: unknown placement {spec.get('placement')!r}")
        if spec.get("movement") is not None and spec.get("movement") not in MOVEMENTS:
            errs.append(f"{label}: unknown movement {spec.get('movement')!r}")
        if spec.get("capture") is not None and spec.get("capture") not in CAPTURES:
            errs.append(f"{label}: unknown capture {spec.get('capture')!r}")
        allowed_dirs = set(HEX_AXES) if topology == "hex" else set(DIRECTIONS)
        for d in spec.get("directions") or []:
            if d not in allowed_dirs:
                errs.append(f"{label}: unknown direction {d!r} for {topology} topology")
        if topology != "square":
            if spec.get("placement") == "gravity":
                errs.append(f"{label}: gravity placement is only supported on square boards")
            if spec.get("group_diagonal"):
                errs.append(f"{label}: group_diagonal is only supported on square boards")
        if topology == "graph":
            if spec.get("movement") in ("slide", "queen"):
                errs.append(f"{label}: movement rule {spec.get('movement')!r} is not supported on graph boards")
            if spec.get("capture") in ("custodian", "flip"):
                errs.append(f"{label}: capture {spec.get('capture')!r} is not supported on graph boards")
    if errs:
        return errs
    if s0.get("win_type") in ("royal", "area") or s1.get("win_type") in ("royal", "area"):
        errs.append("win_type=royal/area requires a piece or go ruleset")
    if s0.get("win_type") != s1.get("win_type"):
        errs.append("both players must share the same win_type")
    if s0.get("win_type") == "majority" and bool(s0.get("misere")) != bool(s1.get("misere")):
        errs.append("majority objective needs the same misere setting for both players")
    if w > MAX_CLASSIC_SIZE or h > MAX_CLASSIC_SIZE:
        errs.append(f"classic board larger than {MAX_CLASSIC_SIZE}x{MAX_CLASSIC_SIZE}")
    for label, spec in (("X", s0), ("O", s1)):
        if mode == "place":
            if spec.get("placement") is None:
                errs.append(f"{label}: mode=place needs a placement rule")
            if spec.get("movement") is not None:
                errs.append(f"{label}: mode=place cannot use movement")
        elif mode == "move":
            if spec.get("movement") is None:
                errs.append(f"{label}: mode=move needs a movement rule")
            if spec.get("placement") is not None:
                errs.append(f"{label}: mode=move cannot use placement")
        elif mode == "tempo":
            if spec.get("placement") is None:
                errs.append(f"{label}: mode=tempo needs a placement rule for the placement step")
            if spec.get("movement") is None:
                errs.append(f"{label}: mode=tempo needs a movement rule for the movement step")
        else:
            if spec.get("placement") is None and spec.get("movement") is None:
                errs.append(f"{label}: has no available action type in mode={mode}")
            if initial == "none" and spec.get("placement") is None:
                errs.append(f"{label}: has no stones to move and no placement in mode={mode}")
        if spec.get("capture") == "replacement" and spec.get("placement") == "gravity" and mode != "move":
            errs.append(f"{label}: replacement capture is not supported together with gravity placement")
    if mode == "place" and initial != "none":
        errs.append("mode=place requires initial=none")
    if mode == "move" and initial == "none":
        errs.append("mode=move needs initial stones")
    if errs:
        return errs
    for idx, (label, spec) in enumerate((("X", s0), ("O", s1))):
        _objective_errors(label, spec, w, h, blocked, errs, topo=topo, player=idx)
    if errs:
        return errs
    if initial == "corners":
        if 0 in blocked or (n - 1) in blocked:
            errs.append("initial corners are blocked")
    boards = _initial_bits(w, h, blocked, initial)
    if initial in ("corners", "checker") and not errs:
        for idx, (label, spec) in enumerate((("X", s0), ("O", s1))):
            board = boards[idx]
            wt = spec.get("win_type")
            if wt == "line":
                masks = line_window_masks_wh(
                    w, h, blocked, int(spec.get("k", 3)), tuple(spec.get("directions") or ())
                )
                if has_line(board, masks):
                    errs.append(f"{label}: initial setup already contains a winning line")
            elif wt == "group":
                if has_group(
                    board,
                    int(spec.get("k", 3)),
                    w,
                    h,
                    bool(spec.get("group_diagonal", False)),
                ):
                    errs.append(f"{label}: initial setup already contains a winning group")
            elif wt == "connect":
                if has_connection(board, w, h, idx):
                    errs.append(f"{label}: initial setup already connects the edges")
            elif wt == "goal":
                if _goal_met(spec, board):
                    errs.append(f"{label}: initial setup already satisfies the goal objective")
    if setup.get("pie_rule"):
        if initial != "none":
            errs.append("pie rule requires initial=none")
        if mode == "tempo":
            errs.append("pie rule is not supported with tempo mode")
        if mode == "move" or s0.get("placement") is None:
            errs.append("pie rule requires placement to be possible on the first move")
    if not (n <= max_turns <= 4 * n):
        errs.append(f"max_turns {max_turns} should be between {n} and {4 * n}")
    return errs


def _objective_proxy(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "k": int(spec.get("k", 3)),
        "directions": tuple(spec.get("directions") or ()),
    }


def playout_stats_program(program: dict[str, Any], playouts: int = 16, seed: int = 0) -> dict[str, Any]:
    from autogamer.engine.game import DRAW, ONGOING, compile_rules, initial_state, legal_actions, step

    compiled = compile_rules(program)
    rng = np.random.default_rng(seed)
    st0 = initial_state(compiled)
    lengths: list[int] = []
    outcomes = [0, 0, 0]
    branch_sum = 0
    step_sum = 0
    hit_cap = 0
    for _ in range(playouts):
        st = st0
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
        lengths.append(steps)
        step_sum += steps
        branch_sum += branching
        if st.result == ONGOING:
            hit_cap += 1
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


def validate_program_playable(
    program: dict[str, Any], playouts: int = 12, seed: int = 0
) -> tuple[bool, list[str], dict[str, Any]]:
    from autogamer.engine.game import compile_rules, initial_state, legal_actions, step

    errors = structural_program_errors(program)
    if errors:
        return False, errors, {}
    prog = canonical_program(program)
    try:
        compiled = compile_rules(prog)
        st0 = initial_state(compiled)
    except Exception as exc:
        return False, [f"engine compilation failed: {type(exc).__name__}: {exc}"], {}
    if st0.result != -1:
        return False, ["game is already over at the initial position"], {}
    initial_actions = legal_actions(compiled, st0)
    if not initial_actions:
        return False, ["no legal actions at the initial position"], {}
    for a in initial_actions:
        if step(compiled, st0, a).result == 0:
            return False, ["first player has an immediate winning move"], {}
    stats = playout_stats_program(prog, playouts=playouts, seed=seed)
    if stats["mean_length"] < 2.0:
        return False, ["games end almost immediately"], stats
    special_mode = compiled.piece_mode or compiled.go_mode
    if not special_mode:
        if stats["hit_limit_rate"] >= 0.8:
            return False, ["most random playouts run to the limit without finishing"], stats
        if stats["draw_rate"] >= 1.0 and stats["mean_length"] >= 0.7 * compiled.max_turns:
            return False, ["random playouts always draw at great length"], stats
    return True, [], stats


__all__ = [
    "SUPPORTED_EFFECTS",
    "playout_stats_program",
    "structural_program_errors",
    "validate_program_playable",
]
