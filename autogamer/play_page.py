"""Generate a standalone playable HTML page for any evaluated rule program.

The page embeds a small generic JavaScript implementation of the rule-program
language (placement, movement, replacement/custodian/flip capture, piece
movement/promotion, Go, line/group/majority/goal-zone objectives, misere, pie
rule, initial setups, blocked cells and per-player rules).  It can be played hot-seat, against a
small heuristic bot, or against the trained policy exported from a saved run checkpoint (pure JS
inference over rounded weights with the same features used in training).
"""

from __future__ import annotations

import html
import json
import os
from typing import Any

from autogamer.rules.expr import describe_expr
from autogamer.rules.program import canonical_program, compile_program
from autogamer.rules.program_modules import program_summary
from autogamer.search.store import RunStore


def _player_view(rs: Any, player: int):
    """Return the effective player spec from a program view."""
    spec = getattr(rs, "p0_rules" if player == 0 else "p1_rules", None)
    return spec if spec is not None else rs


class _SpecView:
    def __init__(self, spec: dict[str, Any]):
        self.win_type = str(spec.get("win_type", "line"))
        self.k = int(spec.get("k", 3))
        self.directions = tuple(str(d) for d in spec.get("directions", ()))
        self.group_diagonal = bool(spec.get("group_diagonal", False))
        self.misere = bool(spec.get("misere", False))
        self.placement = spec.get("placement", "any")
        self.movement = spec.get("movement")
        self.capture = spec.get("capture")
        self.expr = spec.get("expr")
        self.goal_cells = tuple(int(c) for c in (spec.get("goal_cells") or ()))
        self.goal_mode = str(spec.get("goal_mode", "all"))
        self.connect_from = tuple(int(c) for c in (spec.get("connect_from") or ()))
        self.connect_to = tuple(int(c) for c in (spec.get("connect_to") or ()))
        self.phase_objectives = tuple(spec.get("phase_objectives") or ())


class _PatternView:
    def __init__(self, pat: dict[str, Any]):
        self.steps = tuple((int(s[0]), int(s[1])) for s in pat.get("steps", ()))
        self.rays = tuple((int(r[0]), int(r[1])) for r in pat.get("rays", ()))
        self.max_range = pat.get("max_range")
        self.capture = str(pat.get("capture", "any"))
        self.relative = bool(pat.get("relative", False))
        self.displacement = str(pat.get("displacement", "none") or "none")


class _PieceView:
    def __init__(self, piece: dict[str, Any]):
        self.id = str(piece.get("id", ""))
        self.royal = bool(piece.get("royal", False))
        self.moves = tuple(_PatternView(m) for m in piece.get("moves", ()))
        self.promotes_to = piece.get("promotes_to")
        self.promotion_cells = piece.get("promotion_cells")
        self.cooldown = int(piece.get("cooldown", 0) or 0)
        self.max_uses = int(piece.get("max_uses", 0) or 0)


class _ProgramView:
    def __init__(self, program: dict[str, Any]):
        p = canonical_program(program)
        board = p["board"]
        setup = p["setup"]
        self.width = int(board["width"])
        self.height = int(board["height"])
        self.topology = str(board.get("topology", "square") or "square")
        self.edges = tuple(tuple(int(c) for c in e) for e in (board.get("edges") or ()))
        self.blocked = tuple(int(c) for c in board.get("blocked", ()))
        self.mode = str(setup.get("mode", "place"))
        self.initial = str(setup.get("initial", "none"))
        self.pie_rule = bool(setup.get("pie_rule", False))
        self.max_turns = int(setup.get("max_turns", 2 * self.width * self.height))
        self.repetition_limit = setup.get("repetition_limit")
        self.komi = float(setup.get("komi", 0.0))
        self.ko_rule = str(setup.get("ko_rule", "simple"))
        self.allow_suicide = bool(setup.get("allow_suicide", False))
        self.passes_to_end = int(setup.get("passes_to_end", 2))
        self.royal_check = bool(setup.get("royal_check", False))
        self.action_points = int(setup.get("action_points", 1) or 1)
        self.regions = tuple(
            tuple(sorted(int(c) for c in region)) for region in (setup.get("regions") or ())
        )
        self.pieces = tuple(_PieceView(piece) for piece in setup.get("pieces", ()))
        self.initial_pieces = tuple(
            (int(i[0]), int(i[1]), str(i[2])) for i in setup.get("initial_pieces", ())
        )
        players = p.get("players") or []
        spec0 = _SpecView(players[0]) if players else _SpecView({})
        spec1 = _SpecView(players[1]) if len(players) > 1 else spec0
        self.win_type = spec0.win_type
        self.k = spec0.k
        self.directions = spec0.directions
        self.group_diagonal = spec0.group_diagonal
        self.misere = spec0.misere
        self.placement = spec0.placement
        self.movement = spec0.movement
        self.capture = spec0.capture
        self.expr = spec0.expr
        self.goal_cells = spec0.goal_cells
        self.goal_mode = spec0.goal_mode
        self.connect_from = spec0.connect_from
        self.connect_to = spec0.connect_to
        self.phases = tuple(setup.get("phases") or ())
        self.phase_objectives = spec0.phase_objectives
        self.p0_rules = None if spec0.__dict__ == spec1.__dict__ else spec0
        self.p1_rules = None if spec0.__dict__ == spec1.__dict__ else spec1
        self.has_movement = self.mode in ("move", "both", "place_then_move", "tempo") or self.mode == "pieces"


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _dirs_label(spec: Any) -> str:
    names = {"h": "horizontal", "v": "vertical", "d1": "diagonal ↘", "d2": "diagonal ↗"}
    return ", ".join(names.get(d, d) for d in spec.directions)


def _goal_text(spec: Any) -> str:
    if spec.win_type == "line":
        text = f"get {spec.k} of your stones in a row ({_dirs_label(spec)})"
    elif spec.win_type == "group":
        conn = "8-connected" if spec.group_diagonal else "4-connected"
        text = f"connect a group of at least {spec.k} of your stones ({conn})"
    elif spec.win_type == "royal":
        text = "capture the opponent's royal piece"
    elif spec.win_type == "area":
        text = "control more area than your opponent when the game ends"
    elif spec.win_type == "connect":
        cf = list(getattr(spec, "connect_from", ()) or ())
        ct = list(getattr(spec, "connect_to", ()) or ())
        if cf or ct:
            text = (
                "connect your stones between the designated terminal cells "
                f"(from {cf or 'edge'} to {ct or 'edge'})"
            )
        else:
            text = (
                "connect your stones from one edge to the opposite edge "
                "(X links top to bottom; O links left to right)"
            )
    elif spec.win_type == "expr":
        text = (
            "satisfy the custom objective: "
            + (describe_expr(spec.expr) if spec.expr else "missing expression")
        )
    elif spec.win_type == "territory":
        text = (
            "control more region cells than your opponent when the game ends "
            "(each region goes to the player with more stones in it)"
        )
    elif spec.win_type == "goal":
        cells = list(getattr(spec, "goal_cells", ()) or ())
        gmode = getattr(spec, "goal_mode", "all")
        cell_txt = ", ".join(str(c) for c in cells) or "none"
        if gmode == "all":
            text = f"control all of your goal cells ({cell_txt})"
        elif gmode == "any":
            text = f"control at least one of your goal cells ({cell_txt})"
        elif gmode == "at_least":
            text = f"control at least {spec.k} of your goal cells ({cell_txt})"
        else:
            text = f"control your goal cells ({cell_txt})"
    else:
        text = "have more stones than your opponent when the game ends"
    if spec.misere and spec.win_type not in ("royal", "area", "connect"):
        text += " — but completing that objective loses (misère)"
    return text


_PIECE_ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))
_PIECE_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_PIECE_KING = _PIECE_ORTHO + _PIECE_DIAG
_PIECE_KNIGHT = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)


def _steps_label(steps: tuple[tuple[int, int], ...]) -> str:
    s = frozenset(tuple(v) for v in steps)
    if s == frozenset(_PIECE_KING):
        return "one step in any direction"
    if s == frozenset(_PIECE_KNIGHT):
        return "a knight's jump"
    if s == frozenset(_PIECE_ORTHO):
        return "one step orthogonally"
    if s == frozenset(_PIECE_DIAG):
        return "one step diagonally"
    return "leaps " + ", ".join(f"({dx:+d},{dy:+d})" for dx, dy in sorted(s))


def _rays_label(rays: tuple[tuple[int, int], ...]) -> str:
    s = frozenset(tuple(v) for v in rays)
    if s == frozenset(_PIECE_ORTHO):
        return "orthogonally"
    if s == frozenset(_PIECE_DIAG):
        return "diagonally"
    if s == frozenset(_PIECE_KING):
        return "in any of the 8 directions"
    return "along " + ", ".join(f"({dx:+d},{dy:+d})" for dx, dy in sorted(s))


def _pattern_description(pat) -> str:
    cap = {
        "any": "can move to empty squares or capture",
        "empty": "to empty squares only, non-capturing",
        "capture": "only to capture",
    }.get(pat.capture, pat.capture)
    if getattr(pat, "displacement", "none") == "push":
        cap = "pushes the enemy one square further instead of capturing"
    elif getattr(pat, "displacement", "none") == "swap":
        cap = "swaps places with the enemy instead of capturing"
    parts = []
    if pat.steps:
        parts.append(f"{_steps_label(pat.steps)} ({cap})")
    if pat.rays:
        rng = "any distance" if pat.max_range is None else f"up to {pat.max_range} step" + ("s" if pat.max_range != 1 else "")
        parts.append(f"slides {_rays_label(pat.rays)} {rng} ({cap})")
    text = " or ".join(parts) if parts else "cannot move"
    if pat.relative:
        text += ", oriented from the player's forward direction"
    return text


def _phase_rules_bullet(rs: Any) -> str | None:
    phases = getattr(rs, "phases", ()) or ()
    if len(phases) < 2:
        return None
    specs = getattr(rs, "phase_objectives", ()) or ()
    bits = []
    for i, pdef in enumerate(phases):
        obj = specs[i] if i < len(specs) else {}
        try:
            goal = _goal_text(_SpecView(obj)) if isinstance(obj, dict) and obj else "objective"
        except Exception:
            goal = "objective"
        adv = (pdef or {}).get("advance") if isinstance(pdef, dict) else None
        if isinstance(adv, dict) and adv:
            if adv.get("after_plies") is not None:
                until = f"after {adv.get('after_plies')} actions"
            elif adv.get("on_capture"):
                until = "after a capture"
            else:
                until = "when its trigger fires"
        else:
            until = "final phase"
        bits.append(f"phase {i + 1}: {goal} ({until})")
    return "<strong>Phases:</strong> " + _esc("; ".join(bits)) + "."


def _piece_rules_bullets(rs: Any) -> list[str]:
    spec = _player_view(rs, 0)
    bullets = [f"<strong>Goal:</strong> {_esc(_goal_text(spec))}."]
    pb = _phase_rules_bullet(rs)
    if pb:
        bullets.append(pb)
    has_royal = any(p.royal for p in rs.pieces)
    if has_royal and spec.win_type != "royal":
        bullets.append(
            "<strong>Royal capture:</strong> capturing an opponent's royal piece wins immediately."
        )
    descs = []
    for piece in rs.pieces:
        move_text = " or ".join(_pattern_description(m) for m in piece.moves)
        descs.append(f"{_esc(piece.id)}{' (royal)' if piece.royal else ''}: {_esc(move_text)}")
    bullets.append("<strong>Pieces:</strong> " + "; ".join(descs) + ".")
    promo_bits = []
    for piece in rs.pieces:
        if piece.promotes_to:
            promo_bits.append(f"{_esc(piece.id)} promotes to {_esc(piece.promotes_to)} on the far rank")
    if promo_bits:
        bullets.append("<strong>Promotion:</strong> " + "; ".join(promo_bits) + ".")
    res_bits = []
    for piece in rs.pieces:
        bits = []
        if getattr(piece, "cooldown", 0):
            bits.append(f"rests {piece.cooldown} turn(s) after moving")
        if getattr(piece, "max_uses", 0):
            bits.append(f"can move at most {piece.max_uses} time(s)")
        if bits:
            res_bits.append(f"{_esc(piece.id)} " + " and ".join(bits))
    if res_bits:
        bullets.append("<strong>Resources:</strong> " + "; ".join(res_bits) + ".")
    if getattr(rs, "action_points", 1) > 1:
        bullets.append(
            f"<strong>Actions per turn:</strong> You may take up to {rs.action_points} piece moves "
            "on your turn. Use End turn after acting if you do not want to use all actions."
        )
    bullets.append(
        "<strong>Moves:</strong> On your turn, move one of your pieces according to its pattern. "
        "Landing on an opponent's piece captures it when that pattern allows capture; pieces "
        "cannot jump over or land on friendly pieces (unless the pattern is a leap). "
        "Push patterns displace the enemy instead of capturing (needing the next square free), "
        "and swap patterns exchange the two pieces."
    )
    if rs.royal_check:
        bullets.append(
            "<strong>Check:</strong> a move that leaves your royal piece attacked is illegal. "
            "If a player has no legal move while in check, that is checkmate and the opponent wins; "
            "having no legal move while not in check is stalemate and a draw."
        )
    setup = []
    if rs.regions:
        setup.append(
            "; ".join(
                f"region {i + 1}: cells " + ", ".join(str(c) for c in region)
                for i, region in enumerate(rs.regions)
            )
        )
    if rs.blocked:
        setup.append(f"{len(rs.blocked)} blocked square" + ("s" if len(rs.blocked) != 1 else ""))
    setup.append(f"{len(rs.initial_pieces)} starting pieces")
    bullets.append("<strong>Setup:</strong> " + _esc("; ".join(setup)) + ".")
    end_bits = []
    if spec.win_type in ("line", "group"):
        end_bits.append("completing the line or group wins immediately (unless misère, where it loses)")
    elif spec.win_type == "connect":
        end_bits.append("connecting your two edges wins immediately")
    elif spec.win_type == "expr":
        end_bits.append("satisfying the custom objective wins immediately")
    elif spec.win_type == "goal":
        end_bits.append("completing your goal-zone control condition wins immediately")
    if has_royal:
        end_bits.append("capturing a royal piece wins immediately")
    if spec.win_type in ("majority", "territory"):
        if spec.win_type == "territory":
            end_bits.append(
                "when the game ends, the player controlling more region cells wins "
                "(total pieces break ties)"
            )
        else:
            end_bits.append(
                "when the game ends (move limit or no legal moves), the player with more pieces wins "
                "(misère reverses this); ties are draws"
            )
    if rs.royal_check:
        end_bits.append(
            "a player with no legal moves in check loses (checkmate); no legal moves without check is stalemate (draw)"
        )
    else:
        end_bits.append("a player with no legal moves loses")
    if spec.win_type in ("majority", "territory"):
        end_bits.append(f"reaching the {rs.max_turns}-ply limit resolves by score")
    else:
        end_bits.append(f"reaching the {rs.max_turns}-ply limit is a draw")
    bullets.append("<strong>How a game ends:</strong> " + _esc("; ".join(end_bits)) + ".")
    return bullets


def _go_rules_bullets(rs: Any) -> list[str]:
    spec = _player_view(rs, 0)
    wt = spec.win_type
    misere = bool(getattr(spec, "misere", False))
    komi_txt = f"{rs.komi:g}"
    if wt == "area":
        if misere:
            goal = (
                "finish with LESS area than your opponent when the game ends (misère: lower "
                f"area score wins); O receives {komi_txt} komi"
            )
        else:
            goal = (
                "control more area than your opponent when the game ends — your stones plus empty "
                f"points bordered only by your stones; O receives {komi_txt} komi"
            )
    elif wt in ("line", "group"):
        goal = (
            f"{_goal_text(spec)}; if the game ends without that pattern, area scoring (with "
            f"{komi_txt} komi to O) decides the winner"
        )
        if misere:
            goal += "; under misère, completing the pattern loses and a lower final score wins"
    elif wt == "majority":
        if misere:
            goal = (
                "finish with FEWER stones than your opponent when the game ends (misère: lower "
                f"stone total wins; X wins an equal stone count because O receives {komi_txt} komi)"
            )
        else:
            goal = f"have more stones than your opponent when the game ends; O receives {komi_txt} komi"
    elif wt == "territory" and misere:
        goal = (
            "control FEWER region cells than your opponent when the game ends (misère: lower "
            f"territory score wins); O receives {komi_txt} komi"
        )
    else:
        goal = _goal_text(spec)
    bullets = [f"<strong>Goal:</strong> {_esc(goal)}."]
    if misere:
        bullets.append(
            "<strong>Misère:</strong> The winner is reversed — the player with the lower final "
            "score wins. Passing is always legal, so repeatedly passing can force a low-score "
            "outcome in misère Go variants."
        )
    suicide = "Suicide is allowed (the resulting dead own group is removed)." if rs.allow_suicide else "Suicide is forbidden."
    ko = {
        "simple": "Simple ko: a move may not immediately recreate the previous board position.",
        "superko": "Positional superko: no board position may be repeated.",
        "none": "There is no ko restriction.",
    }.get(rs.ko_rule, rs.ko_rule)
    bullets.append(
        "<strong>Moves and capture:</strong> On your turn, place a stone on any empty point or pass. "
        "After a placement, every connected opponent group with no orthogonally adjacent empty point "
        "(liberty) is captured and removed. " + _esc(suicide + " " + ko)
    )
    end_map = {
        "area": "area scoring (stones plus surrounded empty points, with komi)",
        "majority": "stone count plus komi",
        "line": "area scoring, since no line was completed",
        "group": "area scoring, since no group was completed",
    }
    end_result_txt = (
        "the lower final score wins (misère)"
        if misere
        else f"the higher final score wins ({end_map.get(wt, 'area scoring')}); ties are draws"
    )
    bullets.append(
        f"<strong>How a game ends:</strong> {rs.passes_to_end} consecutive passes end the game; "
        f"reaching the {rs.max_turns}-ply limit also ends it. At the end, {end_result_txt}. "
        "Completing the objective immediately wins (unless misère, where completing it loses)."
    )
    return bullets


def _placement_text(spec: Any) -> str:
    p = spec.placement
    if p is None:
        return "cannot place stones"
    if p == "any":
        return "place a stone on any empty square"
    if p == "adjacent_own":
        return "place a stone next to one of your stones (anywhere on the first placement)"
    if p == "adjacent_stones":
        return "place a stone next to an existing stone (anywhere on the first placement)"
    if p == "gravity":
        return "drop a stone into the lowest empty square of a column"
    return f"place using {p}"


def _movement_text(spec: Any) -> str:
    m = spec.movement
    if m is None:
        return "cannot move stones"
    if m == "step":
        return "move one of your stones one step orthogonally"
    if m == "king":
        return "move one of your stones one step in any direction"
    if m == "slide":
        return "slide one of your stones any distance along a row or column (no jumping)"
    if m == "queen":
        return "slide one of your stones any distance in any straight direction (no jumping)"
    if m == "any":
        return "move one of your stones to any other square"
    return f"move using {m}"


def _capture_text(spec: Any) -> str:
    c = spec.capture
    if c == "replacement":
        return "landing on an opponent stone replaces it"
    if c == "custodian":
        return (
            "a new stone that brackets a run of opponent stones orthogonally between itself and "
            "another of your stones removes the bracketed stones"
        )
    if c == "flip":
        return (
            "a new stone that brackets a run of opponent stones orthogonally between itself and "
            "another of your stones flips the bracketed stones to your colour"
        )
    return "no capture"


def _move_text(spec: Any, mode: str) -> str:
    has_place = spec.placement is not None
    has_move = spec.movement is not None
    if mode == "place":
        return f"on your turn, {_placement_text(spec)}" if has_place else "you have no legal moves"
    if mode == "move":
        return f"on your turn, {_movement_text(spec)}" if has_move else "you have no legal moves"
    if mode == "both":
        if has_place and has_move:
            return f"on your turn, either {_placement_text(spec)} or {_movement_text(spec)}"
        if has_place:
            return f"on your turn, {_placement_text(spec)}"
        if has_move:
            return f"on your turn, {_movement_text(spec)}"
        return "you have no legal moves"
    if mode == "tempo":
        if has_place and has_move:
            return (
                f"each turn first {_placement_text(spec)}, then (if any legal move exists) "
                f"{_movement_text(spec)}; if no placement is possible you move directly"
            )
        if has_place:
            return f"on your turn, {_placement_text(spec)}"
        if has_move:
            return f"on your turn, {_movement_text(spec)}"
        return "you have no legal moves"
    if has_place and has_move:
        return (
            f"while any legal placement exists, {_placement_text(spec)}; once no placement is possible, "
            f"on each turn {_movement_text(spec)} instead"
        )
    if has_place:
        return (
            f"while any legal placement exists, {_placement_text(spec)}; "
            f"once no placement is possible, you have no legal moves"
        )
    if has_move:
        return f"on your turn, {_movement_text(spec)} (placement is not available)"
    return "you have no legal moves"


def _rules_bullets(rs) -> list[str]:
    if rs.mode == "pieces":
        return _piece_rules_bullets(rs)
    if rs.mode == "go":
        return _go_rules_bullets(rs)
    s0 = _player_view(rs, 0)
    s1 = _player_view(rs, 1)
    same = s0 == s1
    bullets: list[str] = []
    if rs.topology == "hex":
        bullets.append(
            "<strong>Board:</strong> hex grid; every cell has up to six neighbours, and rows use offset hex coordinates."
        )
    elif rs.topology == "graph":
        bullets.append(
            f"<strong>Board:</strong> graph with {rs.width * rs.height} indexed cells and {len(rs.edges)} edges; "
            "adjacency, movement, connection and capture follow the listed graph edges."
        )

    if same:
        bullets.append(f"<strong>Goal:</strong> {_esc(_goal_text(s0))}.")
    else:
        bullets.append(
            f"<strong>Goal:</strong> X needs to {_esc(_goal_text(s0))}; "
            f"O needs to {_esc(_goal_text(s1))}."
        )
    pb = _phase_rules_bullet(rs)
    if pb:
        bullets.append(pb)

    mode = rs.mode
    t0 = _move_text(s0, mode)
    t1 = _move_text(s1, mode)
    if same or t0 == t1:
        bullets.append(f"<strong>Moves:</strong> {_esc(t0[0].upper() + t0[1:])}.")
    else:
        bullets.append(
            f"<strong>Moves</strong> ({_esc(mode)}): X — {_esc(t0)}; O — {_esc(t1)}."
        )
    any_movement = s0.movement is not None or s1.movement is not None
    if mode == "tempo":
        bullets.append(
            "<strong>Turn tempo:</strong> each turn has a placement step followed by a movement step. "
            "Place a stone first; if you then have a legal move you must move a stone on the same turn, "
            "otherwise the turn passes. If no legal placement exists, the turn starts directly with movement."
        )
    if mode == "place_then_move":
        if any_movement:
            bullets.append(
                "<strong>Turn phases:</strong> placement comes first. Movement only becomes available "
                "after no legal placement exists for the player to move (with unrestricted placement "
                "that means a full board); a game may end before that happens. A player without a "
                "movement rule has no legal moves once placement is no longer possible."
            )
        else:
            bullets.append(
                "<strong>Turn phases:</strong> placement comes first; when no legal placement exists, "
                "the player to move has no legal moves."
            )

    if same:
        if s0.capture:
            bullets.append(f"<strong>Capture:</strong> {_esc(_capture_text(s0))}.")
    else:
        if s0.capture != s1.capture:
            bullets.append(
                f"<strong>Capture:</strong> X — {_esc(_capture_text(s0))}; "
                f"O — {_esc(_capture_text(s1))}."
            )
        elif s0.capture:
            bullets.append(f"<strong>Capture:</strong> {_esc(_capture_text(s0))}.")

    extra: list[str] = []
    if rs.initial == "corners":
        extra.append("X starts in the top-left corner and O in the bottom-right")
    elif rs.initial == "checker":
        extra.append("the board starts with a checkerboard of stones, X on even squares")
    if rs.blocked:
        extra.append(f"{len(rs.blocked)} blocked square" + ("s" if len(rs.blocked) != 1 else ""))
    if rs.pie_rule:
        extra.append("after X's first placement, O may use the pie rule to swap sides instead of moving")
    if rs.regions:
        reg_txt = "; ".join(
            f"region {i + 1}: cells " + ", ".join(str(c) for c in region)
            for i, region in enumerate(rs.regions)
        )
        extra.append(reg_txt)
    if extra:
        bullets.append("<strong>Setup:</strong> " + _esc("; ".join(extra)) + ".")
    end_bits: list[str] = []
    if rs.win_type in ("line", "group"):
        end_bits.append("completing the line or group wins immediately (unless misère, where completing it loses)")
        if not any_movement:
            end_bits.append("a full board without a winner is a draw")
        else:
            end_bits.append("a player with no legal moves loses")
    elif rs.win_type == "expr":
        end_bits.append("satisfying the custom objective wins immediately (unless misère, where it loses)")
        if not any_movement:
            end_bits.append("a full board without a winner is a draw")
        else:
            end_bits.append("a player with no legal moves loses")
    elif rs.win_type == "goal":
        end_bits.append("controlling the required goal cells wins immediately (unless misère, where it loses)")
        if not any_movement:
            end_bits.append("a full board without a winner is a draw")
        else:
            end_bits.append("a player with no legal moves loses")
    elif rs.win_type == "connect":
        end_bits.append("connecting your two edges wins immediately")
        if not any_movement:
            end_bits.append("a full board without a connection is a draw")
        else:
            end_bits.append("a player with no legal moves loses")
    elif rs.win_type == "majority":
        end_bits.append("when the game ends the player with more stones wins (misère reverses this); ties are draws")
    elif rs.win_type == "territory":
        end_bits.append("when the game ends the player controlling more region cells wins (total stones break ties)")
    else:
        end_bits.append("the game ends when the objective is met or no moves remain")
    if rs.repetition_limit is not None:
        end_bits.append(
            f"threefold repetition or reaching the {rs.max_turns}-ply limit is a draw"
        )
    else:
        end_bits.append(f"reaching the {rs.max_turns}-ply limit resolves the game (draw for non-scoring objectives)")
    bullets.append("<strong>How a game ends:</strong> " + _esc("; ".join(end_bits)) + ".")
    if rs.pie_rule:
        bullets.append(
            "<strong>Pie rule:</strong> when the Swap button appears on O's first turn, O can take "
            "over X's position instead of playing a move."
        )
    return bullets


def _opponent_options(has_model: bool) -> str:
    choices = [("model", "Trained model"), ("bot", "Practice bot"), ("human", "Two players")]
    if not has_model:
        choices = choices[1:]
    return "".join(
        f'<option value="{value}"{" selected" if idx == 0 else ""}>{label}</option>'
        for idx, (value, label) in enumerate(choices)
    )


def render_play_page(
    record: dict[str, Any],
    run_name: str = "",
    model: dict[str, Any] | None = None,
) -> str:
    if record.get("program") is None:
        raise ValueError("evaluation record has no rule program; migrate the run first")
    program = canonical_program(record["program"])
    rs = _ProgramView(program)
    h = record.get("program_hash") or ""
    page_summary = record.get("summary") or program_summary(program)
    title = f"Play · {page_summary}"
    rules_html = "".join(f"<li>{b}</li>" for b in _rules_bullets(rs))
    program_json = json.dumps(program, sort_keys=True).replace("</", "<\\/")
    plan_json = json.dumps(
        compile_program(program), sort_keys=True
    ).replace("</", "<\\/")
    if model is not None:
        label = str(model.get("label") or "trained model")
        mode_note = (
            f"You play X. The bot plays O with the trained policy ({label}). "
            "Click a highlighted stone to see where it can move."
        )
        model_json = json.dumps(
            model, sort_keys=True, separators=(",", ":")
        ).replace("</", "<\\/")
    else:
        mode_note = (
            "You play X. The bot plays O with a small built-in heuristic — "
            "not the trained model. Click a highlighted stone to see where it can move."
        )
        model_json = "null"
    page = _TEMPLATE
    replacements = {
        "__TITLE__": _esc(title),
        "__RUN_NAME__": _esc(run_name),
        "__HASH__": _esc(h),
        "__SUMMARY__": _esc(page_summary),
        "__RULES_HTML__": rules_html,
        "__PROGRAM_JSON__": program_json,
        "__RULE_PLAN_JSON__": plan_json,
        "__PLAY_MODEL_JSON__": model_json,
        "__OPPONENT_OPTIONS__": _opponent_options(model is not None),
        "__MODE_NOTE__": _esc(mode_note),
        "__CSS__": _CSS,
        "__ENGINE_JS__": PLAY_ENGINE_JS,
        "__MODEL_JS__": PLAY_MODEL_JS,
        "__APP_JS__": PLAY_APP_JS,
    }
    for key, value in replacements.items():
        page = page.replace(key, value)
    return page


def find_play_model(
    run_dir: str,
    program_hash: str,
    seed: int | None = None,
) -> tuple[str, str] | None:
    """Find the best saved checkpoint for a program in a run directory.

    Verified (larger, deeper) finalists are preferred over full-evaluation
    models, and the lowest seed wins unless ``seed`` is given.  Returns
    ``(checkpoint_path, label)`` or ``None`` when no checkpoint is saved.
    """
    model_dirs = (
        (os.path.join(run_dir, "models", "verified"), "verified model"),
        (os.path.join(run_dir, "models"), "trained model"),
    )
    for directory, kind in model_dirs:
        if not os.path.isdir(directory):
            continue
        prefix = f"{program_hash}_s"
        found: list[tuple[int, str]] = []
        for name in os.listdir(directory):
            if not (name.startswith(prefix) and name.endswith(".pt")):
                continue
            mid = name[len(prefix) : -len(".pt")]
            if not mid.isdigit():
                continue
            s = int(mid)
            if seed is not None and s != int(seed):
                continue
            found.append((s, os.path.join(directory, name)))
        if found:
            found.sort()
            s, path = found[0]
            return path, f"{kind}, seed {s}"
    return None


def generate_play_page(
    run_dir: str,
    program_hash: str,
    out_path: str | None = None,
    *,
    model_path: str | None = None,
    seed: int | None = None,
    include_model: bool = True,
) -> str:
    """Write a standalone playable HTML page for ``program_hash`` from a run.

    Saved checkpoints for the program (``models/verified`` preferred over
    ``models``) are embedded by default so the page can offer the trained
    policy as an opponent.  Pass ``model_path`` to embed a specific checkpoint,
    or ``include_model=False`` to keep the heuristic-only page.
    """
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    store = RunStore(run_dir)
    try:
        rec = None
        for fidelity in ("full", "verified", "proxy"):
            if store.has(program_hash, fidelity):
                rec = store.record_for(program_hash, fidelity)
                if rec is not None:
                    break
        if rec is None:
            rec = store.record_for(program_hash)
    finally:
        store.close()
    if rec is None:
        raise KeyError(f"no evaluation found for program {program_hash}")
    if not rec.get("valid", False):
        raise ValueError(f"program {program_hash} has an invalid evaluation; cannot build a game")
    if rec.get("program") is None:
        raise ValueError("evaluation record has no rule program; migrate the run first")

    model_payload = None
    if model_path is not None:
        from autogamer.learn.export import export_play_model

        model_payload = export_play_model(
            model_path, rec["program"], label=os.path.basename(model_path)
        )
    elif include_model:
        found = find_play_model(run_dir, program_hash, seed=seed)
        if found is not None:
            ckpt_path, label = found
            from autogamer.learn.export import export_play_model

            model_payload = export_play_model(ckpt_path, rec["program"], label=label)

    html_text = render_play_page(
        rec,
        run_name=os.path.basename(os.path.normpath(run_dir)),
        model=model_payload,
    )
    if out_path is None:
        out_path = os.path.join(run_dir, f"play-{program_hash}.html")
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_text)
    return out_path


# ---------------------------------------------------------------------------
# Generic JavaScript engine (no DOM dependencies; mirrors engine/game.py)
# ---------------------------------------------------------------------------

PLAY_ENGINE_JS = r"""
(function (root) {
  "use strict";

  var DIR_VECTORS = { h: [1, 0], v: [0, 1], d1: [1, 1], d2: [1, -1] };
  var HEX_AXES = { h: [1, 0], d1: [0, 1], d2: [1, -1] };
  var HEX_RAYS = [[1, 0], [0, 1], [1, -1], [-1, 0], [0, -1], [-1, 1]];
  var ORTHO = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  var KING = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  var SHAPE = [0, 1, 5, 25, 150, 1000, 8000];

  function hexToAxial(cell, W) {
    var x = cell % W, y = Math.floor(cell / W);
    return [x - Math.floor((y - (y & 1)) / 2), y];
  }
  function hexFromAxial(q, r, W, H) {
    var y = r, x = q + Math.floor((r - (r & 1)) / 2);
    if (x < 0 || x >= W || y < 0 || y >= H) return -1;
    return y * W + x;
  }
  function hexNeighbors(cell, W, H) {
    var qr = hexToAxial(cell, W), out = [];
    for (var i = 0; i < HEX_RAYS.length; i++) {
      var c = hexFromAxial(qr[0] + HEX_RAYS[i][0], qr[1] + HEX_RAYS[i][1], W, H);
      if (c >= 0) out.push(c);
    }
    out.sort(function (a, b) { return a - b; });
    return out;
  }
  function hexRayCells(cell, W, H, dq, dr) {
    var qr = hexToAxial(cell, W), out = [], step = 1;
    while (true) {
      var c = hexFromAxial(qr[0] + dq * step, qr[1] + dr * step, W, H);
      if (c < 0) break;
      out.push(c);
      step++;
    }
    return out;
  }
  function topologyRays(cell, W, H, topology, dirs) {
    if (topology === "hex") {
      var out = [];
      for (var h = 0; h < HEX_RAYS.length; h++) out.push(hexRayCells(cell, W, H, HEX_RAYS[h][0], HEX_RAYS[h][1]));
      return out;
    }
    if (topology === "graph") return [];
    var x0 = cell % W, y0 = Math.floor(cell / W), rays = [];
    for (var d = 0; d < dirs.length; d++) {
      var ray = [], x = x0 + dirs[d][0], y = y0 + dirs[d][1];
      while (x >= 0 && x < W && y >= 0 && y < H) { ray.push(y * W + x); x += dirs[d][0]; y += dirs[d][1]; }
      rays.push(ray);
    }
    return rays;
  }

  function sharedSpec(rs) {
    return {
      win_type: rs.win_type,
      k: rs.k,
      directions: rs.directions || [],
      group_diagonal: !!rs.group_diagonal,
      misere: !!rs.misere,
      placement: rs.placement === undefined ? null : rs.placement,
      movement: rs.movement === undefined ? null : rs.movement,
      capture: rs.capture === undefined ? null : rs.capture,
      goal_cells: rs.goal_cells || [],
      goal_mode: rs.goal_mode || "all",
      connect_from: rs.connect_from || null,
      connect_to: rs.connect_to || null,
      phase_objectives: rs.phase_objectives || []
    };
  }

  function effectiveSpec(rs, player) {
    if (rs.p0_rules || rs.p1_rules) {
      var s = player === 0 ? rs.p0_rules : rs.p1_rules;
      if (s) {
        return {
          win_type: s.win_type,
          k: s.k,
          directions: s.directions || [],
          group_diagonal: !!s.group_diagonal,
          misere: !!s.misere,
          placement: s.placement === undefined ? null : s.placement,
          movement: s.movement === undefined ? null : s.movement,
          capture: s.capture === undefined ? null : s.capture,
          goal_cells: s.goal_cells || [],
          goal_mode: s.goal_mode || "all",
          connect_from: s.connect_from || null,
          connect_to: s.connect_to || null,
          phase_objectives: s.phase_objectives || []
        };
      }
    }
    return sharedSpec(rs);
  }

  function makeWindows(game, spec) {
    if (spec.win_type !== "line") return [];
    return lineWindowsFor(game, Number(spec.k), spec.directions || []);
  }

  function programToView(program) {
    var board = program.board || {}, setup = program.setup || {};
    var players = program.players || [];
    var specs = players.map(function (s) {
      return {
        win_type: s.win_type,
        k: s.k,
        directions: s.directions || [],
        group_diagonal: !!s.group_diagonal,
        misere: !!s.misere,
        placement: s.placement === undefined ? null : s.placement,
        movement: s.movement === undefined ? null : s.movement,
        capture: s.capture === undefined ? null : s.capture,
        goal_cells: s.goal_cells || [],
        goal_mode: s.goal_mode || "all",
        connect_from: s.connect_from || null,
        connect_to: s.connect_to || null,
        phase_objectives: s.phase_objectives || []
      };
    });
    while (specs.length < 2) specs.push(Object.assign({}, specs[0] || {}));
    var plan = (typeof root !== "undefined" && root.__RULE_PLAN__) ? root.__RULE_PLAN__ : null;
    var mech = plan && plan.mechanics ? plan.mechanics : null;
    if (mech && mech.capture_effect) {
      specs[0].capture = mech.capture_effect[0];
      specs[1].capture = mech.capture_effect[1];
    }
    var legal = mech && mech.legality ? mech.legality : [];
    var hasRoyalSafety = false;
    for (var i = 0; i < legal.length; i++) if (legal[i].id === "royal_safety") hasRoyalSafety = true;
    return {
      width: board.width, height: board.height, blocked: board.blocked || [],
      topology: board.topology || "square", edges: board.edges || [],
      win_type: specs[0].win_type, k: specs[0].k, directions: specs[0].directions || [],
      group_diagonal: !!specs[0].group_diagonal, misere: !!specs[0].misere,
      placement: specs[0].placement, movement: specs[0].movement, capture: specs[0].capture,
      goal_cells: specs[0].goal_cells || [], goal_mode: specs[0].goal_mode || "all",
      regions: setup.regions || [],
      phases: setup.phases || [],
      action_points: Number(setup.action_points || 1),
      mode: setup.mode || "place",
      pie_rule: mech ? !!mech.pie_swap : !!setup.pie_rule,
      initial: setup.initial || "none",
      max_turns: setup.max_turns,
      pieces: setup.pieces || [],
      initial_pieces: setup.initial_pieces || [],
      reserve: setup.reserve || null,
      chain_capture: !!setup.chain_capture,
      komi: Number(setup.komi || 0),
      ko_rule: mech ? mech.ko_rule : (setup.ko_rule || "simple"),
      allow_suicide: mech ? !!mech.allow_suicide : !!setup.allow_suicide,
      passes_to_end: mech ? mech.passes_to_end : Number(setup.passes_to_end || 2),
      royal_check: mech ? hasRoyalSafety : !!setup.royal_check,
      p0_rules: specs[0], p1_rules: specs[1]
    };
  }

  function createGame(input) {
    var program = (input && input.board && input.setup && input.players) ? input : null;
    var rs = program ? programToView(program) : input;
    var W = rs.width, H = rs.height, N = W * H;
    var game = {
      rs: rs, W: W, H: H, N: N,
      specs: [effectiveSpec(rs, 0), effectiveSpec(rs, 1)],
      blocked: new Array(N).fill(false),
      swapAction: N + N * N,
      actionPoints: Number(rs.action_points || 1),
      phases: rs.phases || [],
      phaseCount: (rs.phases && rs.phases.length) || 1,
      maxTurns: rs.max_turns,
      topology: rs.topology || "square",
      edges: rs.edges || [],
      ortho: [], king: [], orthoRays: [], kingRays: [], windows: [[], []],
      hasMovement: false,
      pieceMode: rs.mode === "pieces", goMode: rs.mode === "go",
      passAction: -1, pieceIds: [], pieceRoyal: [],
      piecePromotesTo: [], piecePromotionCells: [],
      pieceCooldown: [], pieceMaxUses: [],
      pieceLeapers: [[], []], pieceRays: [[], []], pieceEffects: [[], []],
      goalCells: [], regions: rs.regions || [], regionCells: [],
      koRule: rs.ko_rule || "simple", komi: Number(rs.komi || 0),
      allowSuicide: !!rs.allow_suicide, passesToEnd: Number(rs.passes_to_end || 2),
      royalCheck: !!rs.royal_check,
      plan: (typeof root !== "undefined" && root.__RULE_PLAN__)
        ? root.__RULE_PLAN__
        : ((input && input.plan) ? input.plan : null),
      lineWindowsCache: {}
    };
    for (var bi = 0; bi < rs.blocked.length; bi++) game.blocked[rs.blocked[bi]] = true;
    var graphAdj = [];
    for (var ga = 0; ga < N; ga++) graphAdj.push([]);
    if (game.topology === "graph") {
      for (var ei = 0; ei < game.edges.length; ei++) {
        var ea = Number(game.edges[ei][0]), eb = Number(game.edges[ei][1]);
        if (ea >= 0 && ea < N && eb >= 0 && eb < N && ea !== eb) {
          graphAdj[ea].push(eb);
          graphAdj[eb].push(ea);
        }
      }
      for (var gj = 0; gj < N; gj++) {
        var uniq = {};
        graphAdj[gj] = graphAdj[gj].filter(function (v) {
          if (uniq[v]) return false;
          uniq[v] = true;
          return true;
        }).sort(function (a, b2) { return a - b2; });
      }
    }
    for (var c = 0; c < N; c++) {
      var x = c % W, y = Math.floor(c / W);
      var on = [], kn = [];
      if (game.topology === "hex") {
        on = hexNeighbors(c, W, H);
        kn = on.slice();
      } else if (game.topology === "graph") {
        on = graphAdj[c].slice();
        kn = on.slice();
      } else {
        for (var d = 0; d < ORTHO.length; d++) {
          var nx = x + ORTHO[d][0], ny = y + ORTHO[d][1];
          if (nx >= 0 && nx < W && ny >= 0 && ny < H) on.push(ny * W + nx);
        }
        for (var k = 0; k < KING.length; k++) {
          var kx = x + KING[k][0], ky = y + KING[k][1];
          if (kx >= 0 && kx < W && ky >= 0 && ky < H) kn.push(ky * W + kx);
        }
      }
      game.ortho.push(on);
      game.king.push(kn);
      game.orthoRays.push(topologyRays(c, W, H, game.topology, ORTHO));
      game.kingRays.push(topologyRays(c, W, H, game.topology, KING));
    }
    game.axisRays = game.orthoRays;
    game.windows[0] = makeWindows(game, game.specs[0]);
    game.windows[1] = makeWindows(game, game.specs[1]);
    var goalSet = {};
    for (var gpl = 0; gpl < 2; gpl++) {
      var gcells = game.specs[gpl].goal_cells || [];
      for (var gci = 0; gci < gcells.length; gci++) goalSet[Number(gcells[gci])] = true;
    }
    game.goalCells = Object.keys(goalSet).map(Number).sort(function (a, b2) { return a - b2; });
    var regionSet = {};
    for (var rg = 0; rg < game.regions.length; rg++) {
      var rcells = game.regions[rg] || [];
      for (var rci = 0; rci < rcells.length; rci++) regionSet[Number(rcells[rci])] = true;
    }
    game.regionCells = Object.keys(regionSet).map(Number).sort(function (a, b2) { return a - b2; });
    game.hasMovement = game.pieceMode || !!(game.specs[0].movement || game.specs[1].movement);
    if (game.goMode) game.passAction = game.swapAction;
    var reserveCfg = rs.reserve || null;
    game.reserveEnabled = !!reserveCfg;
    game.reserveInitial = reserveCfg && reserveCfg.initial
      ? [Number(reserveCfg.initial[0] || 0), Number(reserveCfg.initial[1] || 0)]
      : [0, 0];
    game.reserveCapture = !!(reserveCfg && reserveCfg.capture_to_reserve);
    game.reservePieceType = -1;
    game.chainCapture = !!rs.chain_capture;
    if (game.pieceMode) {
      var pieces = rs.pieces || [];
      game.pieceIds = pieces.map(function (p) { return p.id; });
      if (reserveCfg && reserveCfg.piece !== undefined && reserveCfg.piece !== null) {
        game.reservePieceType = game.pieceIds.indexOf(String(reserveCfg.piece));
      }
      game.pieceRoyal = pieces.map(function (p) { return !!p.royal; });
      game.pieceCooldown = pieces.map(function (p) { return Number(p.cooldown || 0); });
      game.pieceMaxUses = pieces.map(function (p) { return Number(p.max_uses || 0); });
      game.piecePromotesTo = pieces.map(function (p) {
        if (!p.promotes_to) return -1;
        var idx = game.pieceIds.indexOf(String(p.promotes_to));
        return idx;
      });
      game.piecePromotionCells = pieces.map(function (p) {
        if (!p.promotes_to) return [[], []];
        if (Array.isArray(p.promotion_cells) && p.promotion_cells.length === 2) {
          return [p.promotion_cells[0] || [], p.promotion_cells[1] || []];
        }
        var far0 = [], far1 = [];
        for (var px = 0; px < W; px++) {
          far0.push(px);
          far1.push((H - 1) * W + px);
        }
        return [far0, far1];
      });
      var hexPiece = game.topology === "hex";
      for (var pl = 0; pl < 2; pl++) {
        var lepTypes = [], rayTypes = [], effMap = {};
        for (var ti = 0; ti < pieces.length; ti++) {
          var lepCells = [], rayCells = [];
          for (var src = 0; src < N; src++) {
            var sx = src % W, sy = Math.floor(src / W);
            var sq = hexToAxial(src, W);
            var lepMap = {}, rays = [];
            var moves = pieces[ti].moves || [];
            for (var mi = 0; mi < moves.length; mi++) {
              var pat = moves[mi];
              var sgn = (pat.relative && pl === 1) ? -1 : 1;
              var allowEmpty = pat.capture === "any" || pat.capture === "empty";
              var allowCapture = pat.capture === "any" || pat.capture === "capture";
              var disp = pat.displacement || "none";
              var steps = pat.steps || [];
              for (var si = 0; si < steps.length; si++) {
                var sd = [steps[si][0] * sgn, steps[si][1] * sgn];
                var dst = -1, pushDst = null;
                if (hexPiece) {
                  dst = hexFromAxial(sq[0] + sd[0], sq[1] + sd[1], W, H);
                  if (dst < 0 || game.blocked[dst]) continue;
                  if (disp === "push") {
                    var pch = hexFromAxial(sq[0] + 2 * sd[0], sq[1] + 2 * sd[1], W, H);
                    if (pch >= 0 && !game.blocked[pch]) pushDst = pch;
                  }
                } else {
                  var tx = sx + sd[0], ty = sy + sd[1];
                  if (!(tx >= 0 && tx < W && ty >= 0 && ty < H)) continue;
                  dst = ty * W + tx;
                  if (game.blocked[dst]) continue;
                  if (disp === "push") {
                    var pdx = sd[0] === 0 ? 0 : (sd[0] > 0 ? 1 : -1);
                    var pdy = sd[1] === 0 ? 0 : (sd[1] > 0 ? 1 : -1);
                    var px = tx + pdx, py = ty + pdy;
                    if (px >= 0 && px < W && py >= 0 && py < H) {
                      var pc = py * W + px;
                      if (!game.blocked[pc]) pushDst = pc;
                    }
                  }
                }
                var lkey = dst + "|" + disp + "|" + (pushDst === null ? "x" : String(pushDst));
                if (!lepMap[lkey]) lepMap[lkey] = [dst, false, false, disp, pushDst];
                lepMap[lkey][1] = lepMap[lkey][1] || allowEmpty;
                lepMap[lkey][2] = lepMap[lkey][2] || allowCapture;
                var aidL = N + src * N + dst;
                if (disp !== "none") {
                  var ekL = ti + ":" + aidL;
                  if (!effMap[ekL]) effMap[ekL] = [disp, pushDst];
                }
              }
              var rayDirs = pat.rays || [];
              for (var ri = 0; ri < rayDirs.length; ri++) {
                var rd = [rayDirs[ri][0] * sgn, rayDirs[ri][1] * sgn];
                var cells = [], pushCells = [];
                var taken = 0;
                if (hexPiece) {
                  while (true) {
                    if (pat.max_range !== null && pat.max_range !== undefined && taken >= pat.max_range) break;
                    var rcH = hexFromAxial(sq[0] + rd[0] * (taken + 1), sq[1] + rd[1] * (taken + 1), W, H);
                    if (rcH < 0 || game.blocked[rcH]) break;
                    cells.push(rcH);
                    var rpcH = null;
                    if (disp === "push") {
                      var qcH = hexFromAxial(sq[0] + rd[0] * (taken + 2), sq[1] + rd[1] * (taken + 2), W, H);
                      if (qcH >= 0 && !game.blocked[qcH]) rpcH = qcH;
                    }
                    pushCells.push(rpcH);
                    var aidRH = N + src * N + rcH;
                    if (disp !== "none") {
                      var ekRH = ti + ":" + aidRH;
                      if (!effMap[ekRH]) effMap[ekRH] = [disp, rpcH];
                    }
                    taken++;
                  }
                } else {
                  var rx = sx + rd[0], ry = sy + rd[1];
                  while (rx >= 0 && rx < W && ry >= 0 && ry < H) {
                    if (pat.max_range !== null && pat.max_range !== undefined && taken >= pat.max_range) break;
                    var rc = ry * W + rx;
                    if (game.blocked[rc]) break;
                    cells.push(rc);
                    var rpc = null;
                    if (disp === "push") {
                      var qx = rx + rd[0], qy = ry + rd[1];
                      if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
                        var qc = qy * W + qx;
                        if (!game.blocked[qc]) rpc = qc;
                      }
                    }
                    pushCells.push(rpc);
                    var aidR = N + src * N + rc;
                    if (disp !== "none") {
                      var ekR = ti + ":" + aidR;
                      if (!effMap[ekR]) effMap[ekR] = [disp, rpc];
                    }
                    taken++;
                    rx += rd[0];
                    ry += rd[1];
                  }
                }
                if (cells.length) rays.push([cells, allowEmpty, allowCapture, disp, pushCells]);
              }
            }
            var lepList = [];
            var lkeys = Object.keys(lepMap).sort();
            for (var lk = 0; lk < lkeys.length; lk++) {
              lepList.push(lepMap[lkeys[lk]]);
            }
            lepList.sort(function (a, b2) {
              if (a[0] !== b2[0]) return a[0] - b2[0];
              return String(a[3]).localeCompare(String(b2[3]));
            });
            lepCells.push(lepList);
            rayCells.push(rays);
          }
          lepTypes.push(lepCells);
          rayTypes.push(rayCells);
        }
        game.pieceLeapers[pl] = lepTypes;
        game.pieceRays[pl] = rayTypes;
        game.pieceEffects[pl] = effMap;
      }
    }
    return game;
  }

  function cellName(game, cell) {
    return "ABCDEF"[cell % game.W] + String(Math.floor(cell / game.W) + 1);
  }

  function positionKey(board, turn, actionsLeft, tempoStage, reserve0, reserve1, chainCell) {
    var key = board.join("") + "|" + turn;
    if (actionsLeft !== undefined && actionsLeft !== null) key += "|" + actionsLeft;
    if (tempoStage !== undefined && tempoStage !== null) key += "|t" + tempoStage;
    if (reserve0 !== undefined && reserve0 !== null) {
      key += "|r" + Number(reserve0) + "," + Number(reserve1 || 0);
    }
    if (chainCell !== undefined && chainCell !== null) key += "|c" + Number(chainCell);
    return key;
  }

  function countOccurrences(arr, value) {
    var n = 0;
    for (var i = 0; i < arr.length; i++) if (arr[i] === value) n++;
    return n;
  }

  function initialBoard(game) {
    var b = new Array(game.N).fill(0);
    var init = game.rs.initial || "none";
    if (init === "corners") {
      b[0] = 1;
      b[game.N - 1] = 2;
    } else if (init === "checker") {
      for (var c = 0; c < game.N; c++) {
        if (game.blocked[c]) continue;
        var x = c % game.W, y = Math.floor(c / game.W);
        b[c] = ((x + y) % 2 === 0) ? 1 : 2;
      }
    }
    return b;
  }

  function connectTerminals(game, player, spec) {
    var s = spec || game.specs[player] || {};
    if (s.connect_from && s.connect_from.length && s.connect_to && s.connect_to.length) {
      return { from: s.connect_from.map(Number), to: s.connect_to.map(Number) };
    }
    var W = game.W, H = game.H, from = [], to = [];
    if (player === 0) {
      if (s.connect_from && s.connect_from.length) from = s.connect_from.map(Number);
      else for (var x = 0; x < W; x++) from.push(x);
      if (s.connect_to && s.connect_to.length) to = s.connect_to.map(Number);
      else for (var x2 = 0; x2 < W; x2++) to.push((H - 1) * W + x2);
    } else {
      if (s.connect_from && s.connect_from.length) from = s.connect_from.map(Number);
      else for (var y = 0; y < H; y++) from.push(y * W);
      if (s.connect_to && s.connect_to.length) to = s.connect_to.map(Number);
      else for (var y2 = 0; y2 < H; y2++) to.push(y2 * W + (W - 1));
    }
    return { from: from, to: to };
  }

  function connectionPath(game, board, player, spec) {
    var stone = player + 1;
    var prev = {}, seen = {}, queue = [];
    var terms = connectTerminals(game, player, spec);
    var targetSet = {};
    for (var ti = 0; ti < terms.to.length; ti++) targetSet[Number(terms.to[ti])] = true;
    for (var fi = 0; fi < terms.from.length; fi++) {
      var fc = Number(terms.from[fi]);
      if (board[fc] === stone && !seen[fc]) { seen[fc] = true; prev[fc] = -1; queue.push(fc); }
    }
    function isTarget(cell) { return !!targetSet[cell]; }
    var head = 0;
    while (head < queue.length) {
      var cur = queue[head++];
      if (isTarget(cur)) {
        var path = [], walk = cur;
        while (walk !== -1) { path.push(walk); walk = prev[walk]; }
        return path;
      }
      var nn = game.ortho[cur];
      for (var t = 0; t < nn.length; t++) {
        var nb = nn[t];
        if (board[nb] === stone && !seen[nb]) {
          seen[nb] = true; prev[nb] = cur; queue.push(nb);
        }
      }
    }
    return null;
  }

  // ---- generic rule-expression bytecode VM --------------------------------

  function lineWindowsFor(game, k, directions) {
    var key = String(k) + ":" + directions.slice().sort().join(",");
    if (game.lineWindowsCache[key]) return game.lineWindowsCache[key];
    var out = [], seenMasks = {};
    var W = game.W, H = game.H;
    if (game.topology === "graph") {
      var kk = Number(k);
      if (kk >= 2) {
        var path = [];
        function walkGraph(cur, visited, depth) {
          if (depth === kk) {
            var cellsG = path.slice().sort(function (a, b) { return a - b; });
            var mkG = cellsG.join(",");
            if (!seenMasks[mkG]) { seenMasks[mkG] = true; out.push(cellsG); }
            return;
          }
          var nbg = game.ortho[cur] || [];
          for (var gi = 0; gi < nbg.length; gi++) {
            var nbG = nbg[gi];
            if (game.blocked[nbG]) continue;
            if (visited[nbG]) continue;
            visited[nbG] = true;
            path.push(nbG);
            walkGraph(nbG, visited, depth + 1);
            path.pop();
            visited[nbG] = false;
          }
        }
        for (var sg = 0; sg < game.N; sg++) {
          if (game.blocked[sg]) continue;
          var vis = {};
          vis[sg] = true;
          path.push(sg);
          walkGraph(sg, vis, 1);
          path.pop();
        }
      }
      game.lineWindowsCache[key] = out;
      return out;
    }
    for (var di = 0; di < directions.length; di++) {
      if (game.topology === "hex") {
        var axis = HEX_AXES[directions[di]];
        if (!axis) continue;
        for (var c0 = 0; c0 < game.N; c0++) {
          if (game.blocked[c0]) continue;
          var qr = hexToAxial(c0, W), cells = [], ok = true;
          for (var hi = 0; hi < k; hi++) {
            var hc = hexFromAxial(qr[0] + axis[0] * hi, qr[1] + axis[1] * hi, W, H);
            if (hc < 0 || game.blocked[hc]) { ok = false; break; }
            cells.push(hc);
          }
          if (ok) {
            var mk = cells.slice().sort(function (a, b) { return a - b; }).join(",");
            if (!seenMasks[mk]) { seenMasks[mk] = true; out.push(cells); }
          }
        }
        continue;
      }
      var vec = DIR_VECTORS[directions[di]];
      if (!vec) continue;
      var dx = vec[0], dy = vec[1];
      for (var y = 0; y < H; y++) {
        for (var x = 0; x < W; x++) {
          var cells2 = [], ok2 = true;
          for (var i = 0; i < k; i++) {
            var nx = x + i * dx, ny = y + i * dy;
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) { ok2 = false; break; }
            var c = ny * W + nx;
            if (game.blocked[c]) { ok2 = false; break; }
            cells2.push(c);
          }
          if (ok2) out.push(cells2);
        }
      }
    }
    game.lineWindowsCache[key] = out;
    return out;
  }

  function ruleLine(game, board, player, k, directions) {
    var stone = player + 1;
    var wins = lineWindowsFor(game, Number(k), directions || []);
    for (var i = 0; i < wins.length; i++) {
      var all = true;
      for (var j = 0; j < wins[i].length; j++) {
        if (board[wins[i][j]] !== stone) { all = false; break; }
      }
      if (all) return true;
    }
    return false;
  }

  function ruleGroup(game, board, player, k, diagonal) {
    var stone = player + 1;
    var seen = {}, nbrs = diagonal ? game.king : game.ortho;
    for (var c = 0; c < game.N; c++) {
      if (board[c] !== stone || seen[c]) continue;
      var stack = [c], size = 0;
      seen[c] = true;
      while (stack.length) {
        var cur = stack.pop();
        size++;
        if (size >= Number(k)) return true;
        var nn = nbrs[cur];
        for (var t = 0; t < nn.length; t++) {
          if (board[nn[t]] === stone && !seen[nn[t]]) { seen[nn[t]] = true; stack.push(nn[t]); }
        }
      }
    }
    return false;
  }

  function ruleConnect(game, board, player, source, target) {
    var stone = player + 1, W = game.W, H = game.H;
    var sp = (game.specs[player] || {});
    var defaultPair = player === 0 ? ["top", "bottom"] : ["left", "right"];
    if ((sp.connect_from || sp.connect_to) && source === defaultPair[0] && target === defaultPair[1]) {
      return connectionPath(game, board, player, sp) !== null;
    }
    var starts = [];
    function onEdge(cell, edge) {
      var x = cell % W, y = Math.floor(cell / W);
      if (edge === "top") return y === 0;
      if (edge === "bottom") return y === H - 1;
      if (edge === "left") return x === 0;
      if (edge === "right") return x === W - 1;
      return false;
    }
    for (var c = 0; c < game.N; c++) {
      if (board[c] === stone && onEdge(c, source)) starts.push(c);
    }
    if (!starts.length) return false;
    var seen = {}, queue = starts.slice();
    for (var si = 0; si < starts.length; si++) seen[starts[si]] = true;
    var head = 0;
    while (head < queue.length) {
      var cur = queue[head++];
      if (onEdge(cur, target)) return true;
      var nn = game.ortho[cur];
      for (var t = 0; t < nn.length; t++) {
        var nb = nn[t];
        if (board[nb] === stone && !seen[nb]) { seen[nb] = true; queue.push(nb); }
      }
    }
    return false;
  }

  function ruleRing(game, board, player) {
    var stone = player + 1, W = game.W, H = game.H;
    var seen = {}, queue = [];
    function pushStart(c) {
      if (board[c] !== stone && !seen[c]) { seen[c] = true; queue.push(c); }
    }
    for (var x = 0; x < W; x++) { pushStart(x); pushStart((H - 1) * W + x); }
    for (var y = 0; y < H; y++) { pushStart(y * W); pushStart(y * W + W - 1); }
    var head = 0;
    while (head < queue.length) {
      var cur = queue[head++];
      var nn = game.ortho[cur];
      for (var t = 0; t < nn.length; t++) {
        var nb = nn[t];
        if (board[nb] !== stone && !seen[nb]) { seen[nb] = true; queue.push(nb); }
      }
    }
    for (var c = 0; c < game.N; c++) {
      if (!game.blocked[c] && board[c] !== stone && !seen[c]) return true;
    }
    return false;
  }

  function ruleAreaScore(game, board, player) {
    var mine = player + 1, theirs = 1 - player + 1;
    var score = 0, remaining = {}, queue = [];
    for (var c = 0; c < game.N; c++) {
      if (game.blocked[c]) continue;
      if (board[c] === mine) score++;
      else if (board[c] === 0) remaining[c] = true;
    }
    for (var start = 0; start < game.N; start++) {
      if (!remaining[start]) continue;
      delete remaining[start];
      queue = [start];
      var region = 0, touchesMine = false, touchesTheirs = false, head = 0;
      while (head < queue.length) {
        var cur = queue[head++];
        region++;
        var nn = game.ortho[cur];
        for (var t = 0; t < nn.length; t++) {
          var nb = nn[t];
          if (game.blocked[nb]) continue;
          if (board[nb] === mine) touchesMine = true;
          else if (board[nb] === theirs) touchesTheirs = true;
          else if (remaining[nb]) { delete remaining[nb]; queue.push(nb); }
        }
      }
      if (touchesMine && !touchesTheirs) score += region;
    }
    return score;
  }

  function ruleRoyalAttacked(game, board, pieceType, player) {
    if (!game.pieceMode || !pieceType) return false;
    var royal = {}, anyRoyal = false;
    for (var c = 0; c < game.N; c++) {
      var t = pieceType[c];
      if (board[c] === player + 1 && t >= 0 && game.pieceRoyal[t]) {
        royal[c] = true;
        anyRoyal = true;
      }
    }
    if (!anyRoyal) return false;
    var attacker = 1 - player, oppStone = attacker + 1;
    var lepP = game.pieceLeapers[attacker], rayP = game.pieceRays[attacker];
    for (var src = 0; src < game.N; src++) {
      if (board[src] !== oppStone) continue;
      var at = pieceType[src];
      if (at < 0) continue;
      var leps = lepP[at][src];
      for (var li = 0; li < leps.length; li++) {
        var e = leps[li];
        if (e[2] && (e[3] || "none") === "none" && royal[e[0]]) return true;
      }
      var rays = rayP[at][src];
      for (var ri = 0; ri < rays.length; ri++) {
        var cells = rays[ri][0], allowC = rays[ri][2], dispAtk = rays[ri][3] || "none";
        for (var ci = 0; ci < cells.length; ci++) {
          var dst = cells[ci];
          if (board[dst] !== 0) {
            if (dispAtk === "none" && allowC && royal[dst]) return true;
            break;
          }
        }
      }
    }
    return false;
  }

  function simulatePieceMove(game, state, action) {
    var N = game.N;
    var q = action - N, src = Math.floor(q / N), dst = q % N;
    var b = state.board.slice(), pt = state.pieceType.slice();
    var mover = state.turn, mine = mover + 1, oppStone = 2 - mover;
    var t = pt[src];
    var effect = (game.pieceEffects && game.pieceEffects[mover] && game.pieceEffects[mover][t + ":" + action]) || ["none", null];
    var disp = effect[0] || "none";
    var pushCell = effect[1];
    b[src] = 0;
    pt[src] = -1;
    if (b[dst] === oppStone && (disp === "swap" || disp === "push")) {
      var ot = pt[dst];
      var target = disp === "swap" ? src : pushCell;
      if (target !== null && target !== undefined && target >= 0) {
        b[target] = oppStone;
        pt[target] = ot;
      }
    }
    b[dst] = mine;
    pt[dst] = t;
    return { board: b, pieceType: pt };
  }

  function ruleCellOwner(board, cell) {
    if (board[cell] === 1) return 0;
    if (board[cell] === 2) return 1;
    return -1;
  }

  function ruleCallPrimitive(game, name, args, env, ctx) {
    var board = ctx.board, player = env.player;
    if (name === "line") return ruleLine(game, board, Number(args[0]), Number(args[1]), args[2] || []);
    if (name === "group") return ruleGroup(game, board, Number(args[0]), Number(args[1]), !!args[2]);
    if (name === "connect") return ruleConnect(game, board, Number(args[0]), String(args[1]), String(args[2]));
    if (name === "goal_cells") {
      var gp = Number(args[0]) + 1;
      var cellsG = args[1] || [];
      var modeG = String(args[2] || "all");
      var kG = Number(args[3] || 0);
      var ownedG = 0;
      for (var gi = 0; gi < cellsG.length; gi++) if (board[Number(cellsG[gi])] === gp) ownedG++;
      if (modeG === "all") return cellsG.length > 0 && ownedG === cellsG.length;
      if (modeG === "any") return ownedG > 0;
      if (modeG === "at_least") return ownedG >= Math.max(1, kG);
      return false;
    }
    if (name === "ring") return ruleRing(game, board, Number(args[0]));
    if (name === "region_score") {
      var rp = Number(args[0]) + 1;
      var total = 0;
      for (var ri2 = 0; ri2 < game.regions.length; ri2++) {
        var reg = game.regions[ri2] || [];
        var mineR = 0, oppR = 0;
        for (var rj = 0; rj < reg.length; rj++) {
          var vv = board[Number(reg[rj])];
          if (vv === rp) mineR++;
          else if (vv !== 0) oppR++;
        }
        if (mineR > oppR) total += reg.length;
      }
      return total;
    }
    if (name === "stone_count") {
      var stone = Number(args[0]) + 1, cnt = 0;
      for (var c = 0; c < game.N; c++) if (board[c] === stone) cnt++;
      return cnt;
    }
    if (name === "piece_count") {
      var pl = Number(args[0]);
      if (!ctx.pieceType) return ruleCallPrimitive(game, "stone_count", [args[0]], env, ctx);
      var idx = game.pieceIds.indexOf(String(args[1]));
      if (idx < 0) return 0;
      var c2 = 0;
      for (var c3 = 0; c3 < game.N; c3++) {
        if (board[c3] === pl + 1 && ctx.pieceType[c3] === idx) c2++;
      }
      return c2;
    }
    if (name === "area_score") return ruleAreaScore(game, board, Number(args[0]));
    if (name === "royal_count") {
      var pl2 = Number(args[0]), rc = 0;
      if (!ctx.pieceType) return 0;
      for (var c4 = 0; c4 < game.N; c4++) {
        var pt4 = ctx.pieceType[c4];
        if (board[c4] === pl2 + 1 && pt4 >= 0 && game.pieceRoyal[pt4]) rc++;
      }
      return rc;
    }
    if (name === "royal_attacked") {
      return ruleRoyalAttacked(game, board, ctx.pieceType, Number(args[0]));
    }
    if (name === "has_legal_move") {
      if (!ctx.state) return false;
      var probe = {};
      for (var key in ctx.state) probe[key] = ctx.state[key];
      probe.turn = Number(args[0]);
      probe.result = null;
      probe.board = board;
      probe.pieceType = ctx.pieceType;
      return legalActions(game, probe).length > 0;
    }
    if (name === "cell_owner") return ruleCellOwner(board, Number(args[0]));
    if (name === "cell_is_edge") {
      var cell = Number(args[0]), edge = String(args[1]);
      var x = cell % game.W, y = Math.floor(cell / game.W);
      if (edge === "top") return y === 0;
      if (edge === "bottom") return y === game.H - 1;
      if (edge === "left") return x === 0;
      if (edge === "right") return x === game.W - 1;
      return false;
    }
    if (name === "opponent") return 1 - Number(args[0]);
    throw new Error("unknown rule primitive: " + name);
  }

  function jsonEq(a, b) {
    if (a === b) return true;
    if (typeof a === "object" || typeof b === "object") return JSON.stringify(a) === JSON.stringify(b);
    return false;
  }

  function ruleCoreOp(name, args) {
    if (name === "not") return !args[0];
    if (name === "and") { for (var i = 0; i < args.length; i++) if (!args[i]) return false; return true; }
    if (name === "or") { for (var j = 0; j < args.length; j++) if (args[j]) return true; return false; }
    if (name === "eq") return jsonEq(args[0], args[1]);
    if (name === "ne") return !jsonEq(args[0], args[1]);
    if (name === "lt") return args[0] < args[1];
    if (name === "le") return args[0] <= args[1];
    if (name === "gt") return args[0] > args[1];
    if (name === "ge") return args[0] >= args[1];
    if (name === "add") { var s = 0; for (var k = 0; k < args.length; k++) s += args[k]; return s; }
    if (name === "sub") { var d = args[0]; for (var m = 1; m < args.length; m++) d -= args[m]; return d; }
    if (name === "mul") { var p = 1; for (var n = 0; n < args.length; n++) p *= args[n]; return p; }
    if (name === "if") return args[0] ? args[1] : args[2];
    return undefined;
  }

  var CORE_RULE_OPS = { not: 1, and: 1, or: 1, eq: 1, ne: 1, lt: 1, le: 1, gt: 1, ge: 1, add: 1, sub: 1, mul: 1, "if": 1 };

  function ruleDomain(game, name, env, ctx) {
    var board = ctx.board, out = [];
    var pl = Number(env.player), opp = 1 - pl;
    for (var c = 0; c < game.N; c++) {
      if (game.blocked[c]) continue;
      var v = board[c];
      if (name === "cells") out.push(c);
      else if (name === "empty_cells") { if (v === 0) out.push(c); }
      else if (name === "own_cells") { if (v === pl + 1) out.push(c); }
      else if (name === "opp_cells") { if (v === opp + 1) out.push(c); }
      else if (name === "occupied_cells") { if (v !== 0) out.push(c); }
    }
    return out;
  }

  function evalRuleCode(game, code, env, ctx) {
    var stack = [];
    function run(sub, localEnv) {
      stack = [];
      for (var i = 0; i < sub.length; i++) {
        var ins = sub[i], op = ins[0];
        if (op === "PUSH") stack.push(ins[1]);
        else if (op === "LOAD") {
          if (!Object.prototype.hasOwnProperty.call(localEnv, ins[1])) throw new Error("missing var " + ins[1]);
          stack.push(localEnv[ins[1]]);
        } else if (op === "CALL") {
          var name = ins[1], nargs = Number(ins[2]);
          var args = nargs ? stack.splice(stack.length - nargs, nargs) : [];
          if (CORE_RULE_OPS[name]) stack.push(ruleCoreOp(name, args));
          else stack.push(ruleCallPrimitive(game, name, args, localEnv, ctx));
        } else if (op === "QUANT") {
          var kind = ins[1], domain = ins[2], vname = ins[3], whereCode = ins[4], bodyCode = ins[5];
          var items = ruleDomain(game, domain, localEnv, ctx);
          var values = [];
          for (var ii = 0; ii < items.length; ii++) {
            var child = {};
            for (var kk in localEnv) child[kk] = localEnv[kk];
            child[vname] = items[ii];
            if (whereCode !== null && whereCode !== undefined && !run(whereCode, child)) continue;
            values.push(run(bodyCode, child));
          }
          if (kind === "any") {
            var anyVal = false;
            for (var a = 0; a < values.length; a++) if (values[a]) { anyVal = true; break; }
            stack.push(anyVal);
          } else if (kind === "all") {
            var allVal = true;
            for (var b2 = 0; b2 < values.length; b2++) if (!values[b2]) { allVal = false; break; }
            stack.push(allVal);
          } else stack.push(values.length);
        } else {
          throw new Error("unknown bytecode opcode " + op);
        }
      }
      if (stack.length !== 1) throw new Error("bad stack depth " + stack.length);
      return stack[0];
    }
    return run(code, env);
  }

  function evalObjectiveExpr(game, board, player, pieceType, turn, ply, state) {
    var plan = game.plan;
    if (!plan || !plan.objectives) return false;
    var activePhase = (state && state.phase !== undefined) ? Number(state.phase) : 0;
    var env = {
      player: player, mover: (turn !== undefined && turn !== null) ? turn : player,
      opponent: 1 - player, turn: (turn !== undefined && turn !== null) ? turn : player,
      ply: ply || 0
    };
    var ctx = { board: board, pieceType: pieceType || null, state: state || null };
    for (var i = 0; i < plan.objectives.length; i++) {
      var o = plan.objectives[i];
      if (o.player !== player || (o.outcome && o.outcome !== "win")) continue;
      if (o.phase !== undefined && Number(o.phase) !== activePhase) continue;
      if (String(o.id || "").indexOf("royal_capture") === 0) continue;
      try {
        if (evalRuleCode(game, o.code, env, ctx)) return true;
      } catch (e) { /* ignore malformed/unsupported expression */ }
    }
    return false;
  }

  function isObjectiveWinType(wt) {
    return wt === "line" || wt === "group" || wt === "connect" || wt === "expr" || wt === "goal";
  }

  function isScoreWinType(wt) {
    return wt === "majority" || wt === "territory";
  }

  function goalMet(spec, board, stone) {
    var cells = spec.goal_cells || [];
    if (!cells.length) return false;
    var owned = 0;
    for (var i = 0; i < cells.length; i++) if (board[Number(cells[i])] === stone) owned++;
    var mode = spec.goal_mode || "all";
    if (mode === "all") return owned === cells.length;
    if (mode === "any") return owned > 0;
    if (mode === "at_least") return owned >= Math.max(1, Number(spec.k || 1));
    return false;
  }

  function applyPhaseAfter(game, nextState, mover, captured) {
    var phase = Number(nextState.phase || 0);
    var plies = Number(nextState.phasePlies || 0) + 1;
    if (game.phaseCount <= 1) {
      nextState.phase = phase;
      nextState.phasePlies = 0;
      return nextState;
    }
    if (game.phaseCount > 1) {
      var phases = game.rs.phases || [];
      if (nextState.result === null && phase < game.phaseCount - 1) {
        var adv = (phases[phase] || {}).advance;
        if (adv && typeof adv === "object") {
          var met = true;
          if (adv.after_plies !== undefined && adv.after_plies !== null && plies < Number(adv.after_plies)) met = false;
          if (adv.on_capture && !captured) met = false;
          if (adv.when) {
            var whenCode = null;
            var planP = game.plan;
            if (planP && planP.triggers) {
              for (var tiT = 0; tiT < planP.triggers.length; tiT++) {
                var trg = planP.triggers[tiT];
                if (trg && trg.effects) {
                  for (var eiT = 0; eiT < trg.effects.length; eiT++) {
                    var ef = trg.effects[eiT];
                    if (ef && ef.effect === "advance_phase" && Number(ef.from) === phase) {
                      whenCode = trg.when_code || null;
                    }
                  }
                }
              }
            }
            if (whenCode) {
              try {
                var envP = {
                  player: mover, mover: mover, opponent: 1 - mover,
                  turn: nextState.turn, ply: nextState.ply,
                  phase: phase, phase_plies: plies, captured: captured ? 1 : 0
                };
                var ctxP = { board: nextState.board, pieceType: nextState.pieceType || null, state: nextState };
                if (!evalRuleCode(game, whenCode, envP, ctxP)) met = false;
              } catch (eP) { met = false; }
            }
          }
          if (met) {
            phase += 1;
            plies = 0;
            var stFor = {
              board: nextState.board, pieceType: nextState.pieceType || null,
              phase: phase, phasePlies: plies, turn: nextState.turn,
              ply: nextState.ply, history: nextState.history || []
            };
            for (var k = 0; k < 2; k++) {
              var pl = k === 0 ? mover : 1 - mover;
              if (hasWin(game, nextState.board, pl, nextState.pieceType || null, mover, nextState.ply, stFor)) {
                nextState.result = game.specs[pl].misere ? (1 - pl) : pl;
                break;
              }
            }
          }
        }
      }
    }
    nextState.phase = phase;
    nextState.phasePlies = plies;
    return nextState;
  }

  function specForPhase(game, player, phase) {
    var base = game.specs[player];
    var po = base.phase_objectives || [];
    if (po.length && phase >= 0 && phase < po.length) {
      return Object.assign({}, base, po[phase]);
    }
    return base;
  }

  function hasWin(game, board, player, pieceType, turn, ply, state) {
    var phaseNow = (state && state.phase !== undefined) ? Number(state.phase) : 0;
    var spec = specForPhase(game, player, phaseNow);
    var stone = player + 1;
    if (spec.win_type === "expr") {
      return evalObjectiveExpr(game, board, player, pieceType, turn, ply, state);
    }
    if (spec.win_type === "goal") {
      return goalMet(spec, board, stone);
    }
    if (spec.win_type === "connect") {
      return connectionPath(game, board, player, spec) !== null;
    }
    if (spec.win_type === "line") {
      var wins = game.windows[player];
      for (var i = 0; i < wins.length; i++) {
        var win = wins[i], all = true;
        for (var j = 0; j < win.length; j++) if (board[win[j]] !== stone) { all = false; break; }
        if (all) return true;
      }
      return false;
    }
    if (spec.win_type === "group") {
      var seen = {};
      var nbrs = spec.group_diagonal ? game.king : game.ortho;
      for (var c = 0; c < game.N; c++) {
        if (board[c] !== stone || seen[c]) continue;
        var stack = [c], size = 0;
        seen[c] = true;
        while (stack.length) {
          var cur = stack.pop();
          size++;
          if (size >= spec.k) return true;
          var nn = nbrs[cur];
          for (var t = 0; t < nn.length; t++) {
            if (board[nn[t]] === stone && !seen[nn[t]]) { seen[nn[t]] = true; stack.push(nn[t]); }
          }
        }
      }
      return false;
    }
    return false;
  }

  function winningCells(game, board, player, phase) {
    var spec = specForPhase(game, player, phase === undefined ? 0 : phase);
    var stone = player + 1;
    if (spec.win_type === "line") {
      var wins = game.windows[player];
      for (var i = 0; i < wins.length; i++) {
        var win = wins[i], all = true;
        for (var j = 0; j < win.length; j++) if (board[win[j]] !== stone) { all = false; break; }
        if (all) return win.slice();
      }
    } else if (spec.win_type === "group") {
      var seen = {};
      var nbrs = spec.group_diagonal ? game.king : game.ortho;
      for (var c = 0; c < game.N; c++) {
        if (board[c] !== stone || seen[c]) continue;
        var comp = [], stack = [c];
        seen[c] = true;
        while (stack.length) {
          var cur = stack.pop();
          comp.push(cur);
          var nn = nbrs[cur];
          for (var t = 0; t < nn.length; t++) {
            if (board[nn[t]] === stone && !seen[nn[t]]) { seen[nn[t]] = true; stack.push(nn[t]); }
          }
        }
        if (comp.length >= spec.k) return comp;
      }
    } else if (spec.win_type === "connect") {
      var path = connectionPath(game, board, player, spec);
      if (path) return path;
    } else if (spec.win_type === "goal") {
      if (goalMet(spec, board, stone)) {
        return (spec.goal_cells || []).map(Number).filter(function (c) { return board[c] === stone; });
      }
    }
    return [];
  }

  function isFull(game, board) {
    for (var c = 0; c < game.N; c++) if (!game.blocked[c] && board[c] === 0) return false;
    return true;
  }

  function fullBoardForClassic(game, board) {
    return isFull(game, board);
  }

  function planScoreWinner(game, board) {
    var plan = game.plan;
    if (!plan || !plan.scoring || !plan.scoring.length) return null;
    var vals = { 0: 0, 1: 0 };
    for (var i = 0; i < plan.scoring.length; i++) {
      var e = plan.scoring[i];
      var pl = Number(e.player || 0);
      var env = { player: pl, mover: pl, opponent: 1 - pl, turn: pl, ply: 0 };
      var val = evalRuleCode(game, e.code, env, { board: board, pieceType: null, state: null });
      vals[pl] = Number(val) || 0;
    }
    var s0 = vals[0] || 0, s1 = vals[1] || 0;
    if (Math.abs(s0 - s1) < 1e-9) return "draw";
    var winner = s0 > s1 ? 0 : 1;
    if (game.specs[0].misere) winner = 1 - winner;
    return winner;
  }

  function majorityWinner(game, board) {
    var scored = planScoreWinner(game, board);
    if (scored !== null) return scored;
    var c1 = 0, c2 = 0;
    for (var c = 0; c < game.N; c++) { if (board[c] === 1) c1++; else if (board[c] === 2) c2++; }
    if (c1 === c2) return "draw";
    var winner = c1 > c2 ? 0 : 1;
    if (game.specs[0].misere) winner = 1 - winner;
    return winner;
  }

  function placementTargets(game, spec, state) {
    var p = spec.placement;
    if (p === null || p === undefined) return [];
    var b = state.board, N = game.N, W = game.W, H = game.H;
    var mine = state.turn + 1, opp = 2 - state.turn;
    var replace = spec.capture === "replacement";
    var out = [];
    var c;
    if (p === "any") {
      for (c = 0; c < N; c++) {
        if (game.blocked[c]) continue;
        if (b[c] === 0 || (replace && b[c] === opp)) out.push(c);
      }
      return out;
    }
    if (p === "adjacent_own" || p === "adjacent_stones") {
      var base = [];
      for (c = 0; c < N; c++) {
        if (b[c] === mine || (p === "adjacent_stones" && b[c] === opp)) base.push(c);
      }
      var allowed = new Array(N).fill(false);
      if (base.length === 0) {
        for (c = 0; c < N; c++) if (!game.blocked[c]) allowed[c] = true;
      } else {
        for (var bi = 0; bi < base.length; bi++) {
          var nn = game.king[base[bi]];
          for (var ni = 0; ni < nn.length; ni++) if (!game.blocked[nn[ni]]) allowed[nn[ni]] = true;
        }
      }
      for (c = 0; c < N; c++) {
        if (game.blocked[c] || !allowed[c]) continue;
        if (b[c] === 0 || (replace && b[c] === opp)) out.push(c);
      }
      return out;
    }
    if (p === "gravity") {
      for (var x = 0; x < W; x++) {
        for (var y = H - 1; y >= 0; y--) {
          c = y * W + x;
          if (game.blocked[c]) continue;
          if (b[c] === 0) { out.push(c); break; }
        }
      }
      out.sort(function (a, c2) { return a - c2; });
      return out;
    }
    return out;
  }

  function moveActions(game, spec, state) {
    var mv = spec.movement;
    if (mv === null || mv === undefined) return [];
    var b = state.board, N = game.N, W = game.W, H = game.H;
    var mine = state.turn + 1, opp = 2 - state.turn;
    var replace = spec.capture === "replacement";
    var out = [];
    for (var src = 0; src < N; src++) {
      if (b[src] !== mine) continue;
      var base = N + src * N;
      if (mv === "step" || mv === "king") {
        var nbrs = mv === "step" ? game.ortho[src] : game.king[src];
        for (var i = 0; i < nbrs.length; i++) {
          var dst = nbrs[i];
          if (game.blocked[dst]) continue;
          if (b[dst] === 0 || (replace && b[dst] === opp)) out.push(base + dst);
        }
      } else if (mv === "slide" || mv === "queen") {
        var rays = mv === "slide" ? game.orthoRays[src] : game.kingRays[src];
        for (var d = 0; d < rays.length; d++) {
          for (var di = 0; di < rays[d].length; di++) {
            var dd = rays[d][di];
            if (game.blocked[dd] || b[dd] === mine) break;
            if (b[dd] === 0) {
              out.push(base + dd);
            } else if (b[dd] === opp) {
              if (replace) out.push(base + dd);
              break;
            }
          }
        }
      } else if (mv === "any") {
        for (var t = 0; t < N; t++) {
          if (t === src || game.blocked[t]) continue;
          if (b[t] === 0 || (replace && b[t] === opp)) out.push(base + t);
        }
      }
    }
    return out;
  }

  function pieceActions(game, state) {
    var mover = state.turn, mine = mover + 1, opp = 2 - mover;
    var b = state.board, pt = state.pieceType;
    var lepP = game.pieceLeapers[mover], rayP = game.pieceRays[mover];
    var acts = [], seen = {};
    var useArrA = mover === 0 ? state.uses0 : state.uses1;
    var cdArrA = mover === 0 ? state.cooldown0 : state.cooldown1;
    for (var src = 0; src < game.N; src++) {
      var t = pt[src];
      if (t < 0 || b[src] !== mine) continue;
      if (cdArrA && cdArrA[src] > 0) continue;
      if (useArrA && useArrA[src] >= 0 && useArrA[src] <= 0) continue;
      var base = game.N + src * game.N;
      var leps = lepP[t][src];
      for (var li = 0; li < leps.length; li++) {
        var e = leps[li], dst = e[0], allowEmpty = e[1], allowCapture = e[2], dispL = e[3], pushDstL = e[4];
        var v = b[dst];
        if (v === mine) continue;
        if (v === 0) { if (!allowEmpty) continue; }
        else {
          if (!allowCapture) continue;
          if (dispL === "push") {
            if (pushDstL === null || pushDstL === undefined || pushDstL === src || b[pushDstL] !== 0) continue;
          }
        }
        var a = base + dst;
        if (!seen[a]) { seen[a] = true; acts.push(a); }
      }
      var rays = rayP[t][src];
      for (var ri = 0; ri < rays.length; ri++) {
        var entry = rays[ri], cells = entry[0], allowE = entry[1], allowC = entry[2], dispR = entry[3], pushCellsR = entry[4];
        for (var ci = 0; ci < cells.length; ci++) {
          var dcell = cells[ci], val = b[dcell];
          if (val === 0) {
            if (allowE) {
              var am = base + dcell;
              if (!seen[am]) { seen[am] = true; acts.push(am); }
            }
          } else {
            if (val === opp && allowC) {
              if (dispR === "push") {
                var pcr = pushCellsR ? pushCellsR[ci] : null;
                if (pcr === null || pcr === undefined || pcr === src || b[pcr] !== 0) break;
              }
              var ac = base + dcell;
              if (!seen[ac]) { seen[ac] = true; acts.push(ac); }
            }
            break;
          }
        }
      }
    }
    var effMapP = (game.pieceEffects && game.pieceEffects[mover]) || {};
    var filteredActs = [];
    for (var fi = 0; fi < acts.length; fi++) {
      var fa = acts[fi], fsrc = Math.floor((fa - game.N) / game.N);
      var ft = pt[fsrc];
      var feff = effMapP[ft + ":" + fa];
      if (feff && feff[0] === "push") {
        var fpc = feff[1];
        if (fpc === null || fpc === undefined || fpc === fsrc || b[fpc] !== 0) continue;
      }
      filteredActs.push(fa);
    }
    acts = filteredActs;
    if (game.reserveEnabled) {
      var resNow = mover === 0 ? (state.reserve0 || 0) : (state.reserve1 || 0);
      if (resNow > 0) {
        for (var dc = 0; dc < game.N; dc++) {
          if (b[dc] === 0 && !game.blocked[dc]) acts.push(dc);
        }
      }
    }
    if (game.royalCheck) {
      var safe = [];
      for (var ai = 0; ai < acts.length; ai++) {
        var sim = simulatePieceMove(game, state, acts[ai]);
        if (!ruleRoyalAttacked(game, sim.board, sim.pieceType, state.turn)) safe.push(acts[ai]);
      }
      return safe;
    }
    return acts;
  }

  function goGroupLiberties(game, board, stone, start) {
    var seen = {}, stack = [start], group = [], libs = 0;
    while (stack.length) {
      var cell = stack.pop();
      if (seen[cell]) continue;
      seen[cell] = true;
      group.push(cell);
      var nbrs = game.ortho[cell];
      for (var i = 0; i < nbrs.length; i++) {
        var nb = nbrs[i], v = board[nb];
        if (v === stone) {
          if (!seen[nb]) stack.push(nb);
        } else if (v === 0 && !game.blocked[nb]) {
          libs++;
        }
      }
    }
    return { cells: group, libs: libs };
  }

  function goPlaceResult(game, state, cell, checkLegal) {
    var N = game.N;
    if (cell < 0 || cell >= N) return null;
    if (game.blocked[cell] || state.board[cell] !== 0) return null;
    var mover = state.turn, mine = mover + 1, oppStone = 2 - mover;
    var b = state.board.slice();
    b[cell] = mine;
    var captured = [];
    var nbrs = game.ortho[cell];
    for (var i = 0; i < nbrs.length; i++) {
      var nb = nbrs[i];
      if (b[nb] !== oppStone) continue;
      var gl = goGroupLiberties(game, b, oppStone, nb);
      if (gl.libs === 0) {
        for (var g = 0; g < gl.cells.length; g++) {
          var cc = gl.cells[g];
          if (b[cc] === oppStone) { b[cc] = 0; captured.push(cc); }
        }
      }
    }
    var own = goGroupLiberties(game, b, mine, cell);
    var suicide = [];
    if (own.libs === 0) {
      if (!game.allowSuicide) return null;
      for (var s = 0; s < own.cells.length; s++) {
        if (b[own.cells[s]] === mine) { b[own.cells[s]] = 0; suicide.push(own.cells[s]); }
      }
    }
    if (checkLegal) {
      var nextTurn = 1 - mover;
      var newKey = positionKey(b, nextTurn);
      if (game.koRule === "simple") {
        if (state.history.length >= 2 && newKey === state.history[state.history.length - 2]) return null;
      } else if (game.koRule === "superko") {
        if (state.history.indexOf(newKey) !== -1) return null;
      }
    }
    return { board: b, captured: captured, suicide: suicide };
  }

  function goActions(game, state) {
    var acts = [];
    for (var cell = 0; cell < game.N; cell++) {
      if (state.board[cell] !== 0 || game.blocked[cell]) continue;
      if (goPlaceResult(game, state, cell, true) !== null) acts.push(cell);
    }
    acts.push(game.passAction);
    return acts;
  }

  function goAreaScores(game, board) {
    var N = game.N;
    var score0 = 0, score1 = 0, seen = new Array(N).fill(false);
    for (var c = 0; c < N; c++) {
      if (board[c] === 1) score0++;
      else if (board[c] === 2) score1++;
    }
    for (var start = 0; start < N; start++) {
      if (board[start] !== 0 || game.blocked[start] || seen[start]) continue;
      var stack = [start], regionSize = 0, touches0 = false, touches1 = false;
      seen[start] = true;
      while (stack.length) {
        var cell = stack.pop();
        regionSize++;
        var nbrs = game.ortho[cell];
        for (var i = 0; i < nbrs.length; i++) {
          var nb = nbrs[i], v = board[nb];
          if (v === 1) touches0 = true;
          else if (v === 2) touches1 = true;
          else if (v === 0 && !game.blocked[nb] && !seen[nb]) {
            seen[nb] = true;
            stack.push(nb);
          }
        }
      }
      if (touches0 && !touches1) score0 += regionSize;
      else if (touches1 && !touches0) score1 += regionSize;
    }
    return [score0, score1];
  }

  function goEndResult(game, board) {
    var scored = planScoreWinner(game, board);
    if (scored !== null) return scored;
    var wt = game.rs.win_type || "area";
    if (wt === "majority" || wt === "territory") {
      var c0 = 0, c1 = 0;
      for (var i = 0; i < game.N; i++) { if (board[i] === 1) c0++; else if (board[i] === 2) c1++; }
      var score1 = c1 + game.komi;
      if (c0 === score1) return "draw";
      var winner = c0 > score1 ? 0 : 1;
      if (game.specs[0].misere) winner = 1 - winner;
      return winner;
    }
    var sc = goAreaScores(game, board);
    var s1 = sc[1] + game.komi;
    if (sc[0] > s1) return 0;
    if (s1 > sc[0]) return 1;
    return "draw";
  }

  function classicMoveCaptures(game, state, action) {
    var N = game.N;
    if (action < N || action >= game.swapAction) return false;
    var q = action - N, src = Math.floor(q / N), dst = q % N;
    var mover = state.turn, mine = mover + 1, oppStone = 2 - mover;
    var b = state.board;
    if (b[src] !== mine) return false;
    var spec = game.specs[mover], cap = spec ? spec.capture : null;
    if (cap !== "replacement" && cap !== "custodian" && cap !== "flip") return false;
    if (cap === "replacement") return b[dst] === oppStone;
    if (b[dst] !== 0) return false;
    var bb = b.slice();
    bb[src] = 0;
    bb[dst] = mine;
    var rays = game.axisRays[dst] || [];
    for (var d = 0; d < rays.length; d++) {
      var run = 0;
      for (var ri = 0; ri < rays[d].length; ri++) {
        var cc = rays[d][ri];
        if (bb[cc] === oppStone) run++;
        else {
          if (bb[cc] === mine && run > 0) return true;
          break;
        }
      }
    }
    return false;
  }

  function legalActions(game, state) {
    if (state.result !== null) return [];
    if (game.pieceMode) {
      var pacts = pieceActions(game, state);
      if (game.actionPoints > 1 && (state.actionsLeft || 0) < game.actionPoints) {
        pacts = pacts.concat([game.swapAction]);
      }
      return pacts;
    }
    if (game.goMode) return goActions(game, state);
    var spec = game.specs[state.turn];
    var acts = [];
    var mode = game.rs.mode;
    if (mode === "place") {
      acts = placementTargets(game, spec, state);
    } else if (mode === "move") {
      acts = moveActions(game, spec, state);
    } else if (mode === "both") {
      if (spec.placement !== null && spec.placement !== undefined) acts = placementTargets(game, spec, state);
      if (spec.movement !== null && spec.movement !== undefined) acts = acts.concat(moveActions(game, spec, state));
    } else if (mode === "place_then_move") {
      if (spec.placement !== null && spec.placement !== undefined) acts = placementTargets(game, spec, state);
      if (acts.length === 0 && spec.movement !== null && spec.movement !== undefined) acts = moveActions(game, spec, state);
    } else if (mode === "tempo") {
      var tStage = Number(state.tempoStage || 0);
      if (tStage === 0 && spec.placement !== null && spec.placement !== undefined) {
        acts = placementTargets(game, spec, state);
      }
      if (acts.length === 0 && spec.movement !== null && spec.movement !== undefined) {
        acts = moveActions(game, spec, state);
      }
    }
    if (game.rs.pie_rule && state.ply === 1 && state.turn === 1) {
      var stones = 0;
      for (var c = 0; c < game.N; c++) if (state.board[c] !== 0) stones++;
      if (stones === 1) acts = acts.concat([game.swapAction]);
    }
    if (game.reserveEnabled) {
      var resNowC = state.turn === 0 ? (state.reserve0 || 0) : (state.reserve1 || 0);
      if (resNowC > 0) {
        var dropActs = [];
        for (var rc = 0; rc < game.N; rc++) {
          if (state.board[rc] === 0 && !game.blocked[rc]) dropActs.push(rc);
        }
        acts = dropActs.concat(acts);
      }
    }
    if (game.chainCapture && state.chainCell !== undefined && state.chainCell !== null && state.chainCell >= 0) {
      var chainNow = Number(state.chainCell);
      var filteredChain = [];
      for (var fci = 0; fci < acts.length; fci++) {
        var ca = acts[fci];
        if (ca >= game.N && ca < game.swapAction) {
          var cs = Math.floor((ca - game.N) / game.N);
          if (cs === chainNow && classicMoveCaptures(game, state, ca)) filteredChain.push(ca);
        }
      }
      acts = filteredChain;
    }
    if (game.actionPoints > 1 && (state.actionsLeft || 0) < game.actionPoints) {
      acts = acts.concat([game.swapAction]);
    }
    return acts;
  }

  function decodeAction(game, action) {
    var N = game.N;
    if (game.goMode && action === game.passAction) return { kind: "pass", cell: -1, from: -1, to: -1 };
    if (action === game.swapAction) return { kind: "swap", cell: -1, from: -1, to: -1 };
    if (action < N) return { kind: "place", cell: action, from: -1, to: -1 };
    var q = action - N;
    return { kind: "move", cell: -1, from: Math.floor(q / N), to: q % N };
  }

  function createState(game) {
    if (game.goMode) {
      var goBoard = new Array(game.N).fill(0);
      return {
        board: goBoard, turn: 0, ply: 0, result: null,
        history: [positionKey(goBoard, 0)], passes: 0,
        lastMove: null, lastAction: null, lastAffected: [],
        lastFlips: 0, lastRemoved: 0, winningCells: []
      };
    }
    if (game.pieceMode) {
      var pb = new Array(game.N).fill(0);
      var pt = new Array(game.N).fill(-1);
      var init = game.rs.initial_pieces || [];
      for (var i = 0; i < init.length; i++) {
        var pl = init[i][0], cell = init[i][1], pid = init[i][2];
        var ti = game.pieceIds.indexOf(pid);
        if (ti >= 0) { pb[cell] = pl + 1; pt[cell] = ti; }
      }
      var uses0 = new Array(game.N).fill(-1), uses1 = new Array(game.N).fill(-1);
      var cd0 = new Array(game.N).fill(0), cd1 = new Array(game.N).fill(0);
      for (var ii = 0; ii < init.length; ii++) {
        var ipl = Number(init[ii][0]), icell = Number(init[ii][1]), ipid = String(init[ii][2]);
        var iti = game.pieceIds.indexOf(ipid);
        if (iti < 0) continue;
        var icd = game.pieceCooldown[iti] || 0;
        var imu = game.pieceMaxUses[iti] || 0;
        if (icd > 0 || imu > 0) {
          var uval = imu > 0 ? imu : -1;
          if (ipl === 0) { uses0[icell] = uval; cd0[icell] = 0; }
          else { uses1[icell] = uval; cd1[icell] = 0; }
        }
      }
      var pr0 = game.reserveEnabled ? game.reserveInitial[0] : 0;
      var pr1 = game.reserveEnabled ? game.reserveInitial[1] : 0;
      var pst = {
        board: pb, pieceType: pt, turn: 0, ply: 0, result: null,
        history: [game.reserveEnabled ? positionKey(pb, 0, null, null, pr0, pr1)
          : (game.actionPoints > 1 ? positionKey(pb, 0, game.actionPoints) : positionKey(pb, 0))],
        passes: 0, actionsLeft: game.actionPoints > 1 ? game.actionPoints : 0,
        phase: 0, phasePlies: 0, reserve0: pr0, reserve1: pr1,
        uses0: uses0, uses1: uses1, cooldown0: cd0, cooldown1: cd1,
        lastMove: null, lastAction: null, lastAffected: [],
        lastFlips: 0, lastRemoved: 0, winningCells: []
      };
      if (isObjectiveWinType(game.rs.win_type)) {
        if (hasWin(game, pb, 0, pt, 0, 0, pst)) pst.result = game.specs[0].misere ? 1 : 0;
        else if (hasWin(game, pb, 1, pt, 0, 0, pst)) pst.result = game.specs[1].misere ? 0 : 1;
      }
      if (pst.result === null && legalActions(game, pst).length === 0) {
        if (game.royalCheck) pst.result = ruleRoyalAttacked(game, pb, pt, 0) ? 1 : "draw";
        else pst.result = 1;
      }
      return pst;
    }
    var board = initialBoard(game);
    var cr0 = game.reserveEnabled ? game.reserveInitial[0] : 0;
    var cr1 = game.reserveEnabled ? game.reserveInitial[1] : 0;
    var initHistoryKey = game.chainCapture ? positionKey(board, 0, null, null, null, null, -1)
      : (game.reserveEnabled ? positionKey(board, 0, null, null, cr0, cr1)
      : (game.rs.mode === "tempo" ? positionKey(board, 0, null, 0)
      : (game.actionPoints > 1 ? positionKey(board, 0, game.actionPoints) : positionKey(board, 0))));
    var state = {
      board: board, turn: 0, ply: 0, result: null,
      history: [initHistoryKey],
      passes: 0, actionsLeft: game.actionPoints > 1 ? game.actionPoints : 0,
      phase: 0, phasePlies: 0, tempoStage: 0, reserve0: cr0, reserve1: cr1, chainCell: -1,
      lastMove: null, lastAction: null, lastAffected: [],
      lastFlips: 0, lastRemoved: 0, winningCells: []
    };
    if (isObjectiveWinType(game.rs.win_type)) {
      if (hasWin(game, board, 0, null, 0, 0, state)) state.result = game.specs[0].misere ? 1 : 0;
      else if (hasWin(game, board, 1, null, 0, 0, state)) state.result = game.specs[1].misere ? 0 : 1;
    }
    if (state.result === null) {
      var full = isFull(game, board);
      if (isScoreWinType(game.rs.win_type) && full) {
        state.result = majorityWinner(game, board);
      } else if (legalActions(game, state).length === 0) {
        if (isScoreWinType(game.rs.win_type)) state.result = majorityWinner(game, board);
        else if (full && !game.hasMovement) state.result = "draw";
        else state.result = 1;
      }
    }
    return state;
  }

  function applyPieceDropAction(game, state, action) {
    var N = game.N, dst = action, mover = state.turn, mine = mover + 1, opp = 1 - mover, oppStone = opp + 1;
    if (dst < 0 || dst >= N || game.blocked[dst] || state.board[dst] !== 0) {
      throw new Error("illegal reserve drop destination");
    }
    var t = game.reservePieceType;
    if (t < 0 || t >= game.pieceIds.length) throw new Error("no reserve drop piece type");
    var b = state.board.slice(), pt = state.pieceType.slice();
    var reserve0 = state.reserve0 || 0, reserve1 = state.reserve1 || 0;
    if (mover === 0) {
      if (reserve0 <= 0) throw new Error("no reserve pieces left");
      reserve0--;
    } else {
      if (reserve1 <= 0) throw new Error("no reserve pieces left");
      reserve1--;
    }
    var uses0 = state.uses0 ? state.uses0.slice() : new Array(N).fill(-1);
    var uses1 = state.uses1 ? state.uses1.slice() : new Array(N).fill(-1);
    var cd0 = state.cooldown0 ? state.cooldown0.slice() : new Array(N).fill(0);
    var cd1 = state.cooldown1 ? state.cooldown1.slice() : new Array(N).fill(0);
    var moverUses = mover === 0 ? uses0 : uses1;
    var moverCd = mover === 0 ? cd0 : cd1;
    var mu = Number(game.pieceMaxUses[t] || 0);
    var cdCfg = Number(game.pieceCooldown[t] || 0);
    if (mu > 0 || cdCfg > 0) {
      moverUses[dst] = mu > 0 ? mu : -1;
      moverCd[dst] = 0;
    }
    b[dst] = mine;
    pt[dst] = t;
    var ply = state.ply + 1, nextTurn = 1 - mover, nextActionsLeft = 0;
    if (game.actionPoints > 1) {
      var curLeftD = (state.actionsLeft || 0) > 0 ? state.actionsLeft : game.actionPoints;
      var leftAfterD = curLeftD - 1;
      if (leftAfterD > 0) { nextTurn = mover; nextActionsLeft = leftAfterD; }
      else { nextTurn = 1 - mover; nextActionsLeft = game.actionPoints; }
    }
    if (nextTurn !== mover) {
      var decCdD = nextTurn === 0 ? cd0 : cd1;
      for (var dciD = 0; dciD < decCdD.length; dciD++) {
        if (decCdD[dciD] > 0) decCdD[dciD] = Math.max(0, decCdD[dciD] - 1);
      }
    }
    var historyD = state.history;
    if (game.actionPoints > 1) {
      historyD = state.history.concat([positionKey(b, nextTurn, nextActionsLeft, null, reserve0, reserve1)]);
    }
    var specD = game.specs[mover];
    var resultD = null, winCellsD = [];
    if (isObjectiveWinType(specD.win_type)) {
      if (hasWin(game, b, mover, pt, mover, ply, { board: b, pieceType: pt, phase: state.phase || 0, phasePlies: state.phasePlies || 0 })) {
        resultD = specD.misere ? opp : mover;
        winCellsD = winningCells(game, b, mover);
      }
    }
    if (resultD === null) {
      var fullD = isFull(game, b);
      if (isScoreWinType(game.rs.win_type)) {
        var probeMD = { board: b, pieceType: pt, turn: nextTurn, ply: ply, result: null, history: historyD, actionsLeft: nextActionsLeft, passes: 0, reserve0: reserve0, reserve1: reserve1 };
        if (ply >= game.maxTurns || fullD) resultD = majorityWinner(game, b);
        else if (legalActions(game, probeMD).length === 0) {
          if (game.royalCheck) resultD = ruleRoyalAttacked(game, b, pt, nextTurn) ? mover : "draw";
          else resultD = majorityWinner(game, b);
        }
      } else if (ply >= game.maxTurns) {
        resultD = "draw";
      } else {
        var probeD = { board: b, pieceType: pt, turn: nextTurn, ply: ply, result: null, history: historyD, actionsLeft: nextActionsLeft, passes: 0, reserve0: reserve0, reserve1: reserve1 };
        if (legalActions(game, probeD).length === 0) {
          if (game.royalCheck) resultD = ruleRoyalAttacked(game, b, pt, nextTurn) ? mover : "draw";
          else resultD = mover;
        }
      }
    }
    var outD = {
      board: b, pieceType: pt, turn: nextTurn, ply: ply, result: resultD, history: historyD,
      passes: state.passes || 0,
      actionsLeft: resultD === null ? (game.actionPoints > 1 ? nextActionsLeft : 0) : 0,
      phase: state.phase || 0, phasePlies: state.phasePlies || 0,
      reserve0: reserve0, reserve1: reserve1,
      uses0: uses0, uses1: uses1, cooldown0: cd0, cooldown1: cd1,
      lastMove: dst, lastAction: action, lastAffected: [dst],
      lastFlips: 0, lastRemoved: 0, winningCells: winCellsD
    };
    return applyPhaseAfter(game, outD, mover, false);
  }

  function applyPieceAction(game, state, action) {
    var N = game.N;
    if (game.reserveEnabled && action < N) return applyPieceDropAction(game, state, action);
    if (action < N || action >= game.swapAction) throw new Error("piece programs only support move or drop actions");
    var q = action - N, src = Math.floor(q / N), dst = q % N;
    var mover = state.turn, mine = mover + 1, opp = 1 - mover, oppStone = opp + 1;
    var b = state.board.slice(), pt = state.pieceType.slice();
    var oppCountBefore = 0;
    for (var ob = 0; ob < N; ob++) if (b[ob] === oppStone) oppCountBefore++;
    var t = pt[src];
    if (b[src] !== mine || t < 0) throw new Error("illegal piece move source");
    var uses0 = state.uses0 ? state.uses0.slice() : new Array(N).fill(-1);
    var uses1 = state.uses1 ? state.uses1.slice() : new Array(N).fill(-1);
    var cd0 = state.cooldown0 ? state.cooldown0.slice() : new Array(N).fill(0);
    var cd1 = state.cooldown1 ? state.cooldown1.slice() : new Array(N).fill(0);
    var reserve0 = state.reserve0 || 0, reserve1 = state.reserve1 || 0;
    var moverUses = mover === 0 ? uses0 : uses1;
    var moverCd = mover === 0 ? cd0 : cd1;
    var oppUses = mover === 0 ? uses1 : uses0;
    var oppCd = mover === 0 ? cd1 : cd0;
    if (moverCd[src] > 0) throw new Error("piece is on cooldown");
    if (moverUses[src] >= 0 && moverUses[src] <= 0) throw new Error("piece has no uses left");
    var savedMoverUses = moverUses[src], savedMoverCd = moverCd[src];
    var effect = (game.pieceEffects && game.pieceEffects[mover] && game.pieceEffects[mover][t + ":" + action]) || ["none", null];
    var disp = effect[0] || "none";
    var pushCell = effect[1];
    b[src] = 0;
    pt[src] = -1;
    moverUses[src] = -1;
    moverCd[src] = 0;
    var capturedRoyal = false, removed = 0, affected = [];
    var enemyUses = oppUses[dst], enemyCd = oppCd[dst];
    if (b[dst] === oppStone) {
      if (disp === "swap") {
        var otSwap = pt[dst];
        b[src] = oppStone;
        pt[src] = otSwap;
        oppUses[src] = enemyUses;
        oppCd[src] = enemyCd;
        oppUses[dst] = -1;
        oppCd[dst] = 0;
        b[dst] = mine;
        pt[dst] = t;
        affected.push(src);
        affected.push(dst);
      } else if (disp === "push") {
        if (pushCell === null || pushCell === undefined || pushCell < 0 || pushCell === src || b[pushCell] !== 0) {
          throw new Error("illegal push destination");
        }
        var otPush = pt[dst];
        b[pushCell] = oppStone;
        pt[pushCell] = otPush;
        oppUses[pushCell] = enemyUses;
        oppCd[pushCell] = enemyCd;
        oppUses[dst] = -1;
        oppCd[dst] = 0;
        b[dst] = mine;
        pt[dst] = t;
        affected.push(dst);
        affected.push(pushCell);
      } else {
        if (game.pieceRoyal[pt[dst]]) capturedRoyal = true;
        b[dst] = 0;
        pt[dst] = -1;
        oppUses[dst] = -1;
        oppCd[dst] = 0;
        removed++;
        affected.push(dst);
        b[dst] = mine;
        pt[dst] = t;
      }
    } else {
      b[dst] = mine;
      pt[dst] = t;
    }
    if (savedMoverUses !== undefined) moverUses[dst] = savedMoverUses;
    moverCd[dst] = savedMoverCd || 0;
    if (game.pieceCooldown[t] > 0 || game.pieceMaxUses[t] > 0 || moverUses[dst] !== -1 || moverCd[dst] > 0) {
      if (moverUses[dst] >= 0) moverUses[dst] = Math.max(0, moverUses[dst] - 1);
      moverCd[dst] = game.pieceCooldown[t] > 0 ? game.pieceCooldown[t] + 1 : 0;
    }
    var promoted = false;
    if (game.piecePromotesTo && game.piecePromotesTo.length) {
      var targetType = game.piecePromotesTo[t];
      var zones = game.piecePromotionCells[t];
      if (targetType >= 0 && zones && zones[mover] && zones[mover].indexOf(dst) >= 0) {
        pt[dst] = targetType;
        promoted = true;
        affected.push(dst);
      }
    }
    var oppCountAfter = 0;
    for (var oa = 0; oa < N; oa++) if (b[oa] === oppStone) oppCountAfter++;
    if (game.reserveEnabled && game.reserveCapture && oppCountAfter < oppCountBefore) {
      var gainedPieces = oppCountBefore - oppCountAfter;
      if (mover === 0) reserve0 += gainedPieces;
      else reserve1 += gainedPieces;
    }
    var ply = state.ply + 1;
    var nextTurn = 1 - mover;
    var nextActionsLeft = 0;
    if (game.actionPoints > 1) {
      var curLeft = (state.actionsLeft || 0) > 0 ? state.actionsLeft : game.actionPoints;
      var leftAfter = curLeft - 1;
      if (leftAfter > 0) {
        nextTurn = mover;
        nextActionsLeft = leftAfter;
      } else {
        nextTurn = 1 - mover;
        nextActionsLeft = game.actionPoints;
      }
    }
    if (nextTurn !== mover) {
      var decCd = nextTurn === 0 ? cd0 : cd1;
      for (var dci = 0; dci < decCd.length; dci++) {
        if (decCd[dci] > 0) decCd[dci] = Math.max(0, decCd[dci] - 1);
      }
    }
    var history = game.actionPoints > 1
      ? state.history.concat([positionKey(b, nextTurn, nextActionsLeft)])
      : state.history;
    var spec = game.specs[mover];
    var result = null, winCells = [];
    if (capturedRoyal) {
      result = mover;
    } else if (isObjectiveWinType(spec.win_type)) {
      if (hasWin(game, b, mover, pt, mover, ply, { board: b, pieceType: pt, phase: state.phase || 0, phasePlies: state.phasePlies || 0 })) {
        result = spec.misere ? opp : mover;
        winCells = winningCells(game, b, mover);
      }
    }
    if (result === null) {
      var full = isFull(game, b);
      if (isScoreWinType(game.rs.win_type)) {
        var probeM = { board: b, pieceType: pt, turn: nextTurn, ply: ply, result: null, history: history, actionsLeft: nextActionsLeft, passes: 0, reserve0: reserve0, reserve1: reserve1 };
        if (ply >= game.maxTurns || full) {
          result = majorityWinner(game, b);
        } else if (legalActions(game, probeM).length === 0) {
          if (game.royalCheck) result = ruleRoyalAttacked(game, b, pt, nextTurn) ? mover : "draw";
          else result = majorityWinner(game, b);
        }
      } else if (ply >= game.maxTurns) {
        result = "draw";
      } else {
        var probe = { board: b, pieceType: pt, turn: nextTurn, ply: ply, result: null, history: history, actionsLeft: nextActionsLeft, passes: 0, reserve0: reserve0, reserve1: reserve1 };
        if (legalActions(game, probe).length === 0) {
          if (game.royalCheck) result = ruleRoyalAttacked(game, b, pt, nextTurn) ? mover : "draw";
          else result = mover;
        }
      }
    }
    var outState = {
      board: b, pieceType: pt, turn: nextTurn, ply: ply, result: result, history: history,
      passes: state.passes || 0,
      reserve0: reserve0, reserve1: reserve1,
      actionsLeft: result === null ? (game.actionPoints > 1 ? nextActionsLeft : 0) : 0,
      phase: state.phase || 0, phasePlies: state.phasePlies || 0,
      uses0: uses0, uses1: uses1, cooldown0: cd0, cooldown1: cd1,
      lastMove: dst, lastAction: action, lastAffected: affected,
      lastFlips: 0, lastRemoved: removed, winningCells: winCells
    };
    return applyPhaseAfter(game, outState, mover, oppCountAfter < oppCountBefore);
  }

  function applyGoAction(game, state, action) {
    var mover = state.turn, mine = mover + 1, opp = 1 - mover;
    var ply = state.ply + 1, nextTurn = 1 - mover;
    if (action === game.passAction) {
      var pb = state.board.slice();
      var passes = (state.passes || 0) + 1;
      var phistory = state.history.concat([positionKey(pb, nextTurn)]);
      var presult = null;
      if (passes >= game.passesToEnd || ply >= game.maxTurns) presult = goEndResult(game, pb);
      return {
        board: pb, turn: nextTurn, ply: ply, result: presult, history: phistory, passes: passes,
        lastMove: null, lastAction: action, lastAffected: [],
        lastFlips: 0, lastRemoved: 0, winningCells: []
      };
    }
    var res = goPlaceResult(game, state, action, false);
    if (res === null) throw new Error("illegal Go placement");
    var b = res.board;
    var history = state.history.concat([positionKey(b, nextTurn)]);
    var spec = game.specs[mover];
    var result = null, winCells = [];
    if (isObjectiveWinType(spec.win_type)) {
      if (hasWin(game, b, mover)) {
        result = spec.misere ? opp : mover;
        winCells = winningCells(game, b, mover);
      }
    }
    if (result === null && ply >= game.maxTurns) result = goEndResult(game, b);
    var affected = res.captured.concat(res.suicide);
    return {
      board: b, turn: nextTurn, ply: ply, result: result, history: history, passes: 0,
      lastMove: action, lastAction: action, lastAffected: affected,
      lastFlips: 0, lastRemoved: affected.length, winningCells: winCells
    };
  }

  function applyEndTurn(game, state) {
    if (state.actionsLeft >= game.actionPoints) throw new Error("illegal end-turn before acting");
    var mover = state.turn, nextTurn = 1 - mover, ply = state.ply + 1;
    var actionsLeft = game.actionPoints;
    var history = state.history.concat([positionKey(state.board, nextTurn, actionsLeft)]);
    var eu0 = state.uses0 ? state.uses0.slice() : undefined;
    var eu1 = state.uses1 ? state.uses1.slice() : undefined;
    var ec0 = state.cooldown0 ? state.cooldown0.slice() : undefined;
    var ec1 = state.cooldown1 ? state.cooldown1.slice() : undefined;
    if (ec0 && ec1) {
      var decEnd = nextTurn === 0 ? ec0 : ec1;
      for (var ei = 0; ei < decEnd.length; ei++) {
        if (decEnd[ei] > 0) decEnd[ei] = Math.max(0, decEnd[ei] - 1);
      }
    }
    var next = {
      board: state.board.slice(), pieceType: state.pieceType ? state.pieceType.slice() : undefined,
      turn: nextTurn, ply: ply, result: null, history: history,
      passes: state.passes || 0, actionsLeft: actionsLeft,
      phase: state.phase || 0, phasePlies: state.phasePlies || 0,
      uses0: eu0, uses1: eu1, cooldown0: ec0, cooldown1: ec1,
      lastMove: null, lastAction: game.swapAction, lastAffected: [],
      lastFlips: 0, lastRemoved: 0, winningCells: []
    };
    var result = null;
    if (ply >= game.maxTurns) {
      if (isScoreWinType(game.rs.win_type)) result = majorityWinner(game, next.board);
      else if (game.goMode) result = goEndResult(game, next.board);
      else result = "draw";
    } else if (legalActions(game, next).length === 0) {
      if (isScoreWinType(game.rs.win_type)) result = majorityWinner(game, next.board);
      else if (game.goMode) result = goEndResult(game, next.board);
      else if (game.rs.win_type === "majority" || game.rs.win_type === "territory") result = majorityWinner(game, next.board);
      else result = fullBoardForClassic(game, next.board) && !game.hasMovement ? "draw" : mover;
    }
    next.result = result;
    if (result !== null) next.actionsLeft = 0;
    return applyPhaseAfter(game, next, mover, false);
  }

  function applyAction(game, state, action) {
    if (state.result !== null) throw new Error("game is over");
    if (game.actionPoints > 1 && action === game.swapAction) return applyEndTurn(game, state);
    if (game.pieceMode) return applyPieceAction(game, state, action);
    if (game.goMode) return applyGoAction(game, state, action);
    var N = game.N, W = game.W, H = game.H;
    var b = state.board.slice();
    var mover = state.turn, mine = mover + 1, opp = 1 - mover, oppStone = opp + 1;
    var spec = game.specs[mover];
    var oppCountBeforeC = 0;
    for (var obc = 0; obc < N; obc++) if (state.board[obc] === oppStone) oppCountBeforeC++;
    var affected = [], flips = 0, removed = 0, dest = -1;
    var reserve0 = state.reserve0 || 0, reserve1 = state.reserve1 || 0;
    var isDrop = !!game.reserveEnabled && action !== game.swapAction && action < N;
    if (action === game.swapAction) {
      for (var s = 0; s < N; s++) {
        if (b[s] === 1) b[s] = 2;
        else if (b[s] === 2) b[s] = 1;
      }
    } else if (action < N) {
      dest = action;
      if (isDrop) {
        if (b[dest] !== 0 || game.blocked[dest]) throw new Error("illegal reserve drop");
        if (mover === 0) {
          if (reserve0 <= 0) throw new Error("no reserve stones left");
          reserve0--;
        } else {
          if (reserve1 <= 0) throw new Error("no reserve stones left");
          reserve1--;
        }
        b[dest] = mine;
      } else {
        if (b[dest] !== 0 && !(b[dest] === oppStone && spec.capture === "replacement")) {
          throw new Error("illegal placement");
        }
        b[dest] = mine;
      }
    } else {
      var q = action - N;
      var src = Math.floor(q / N), dst = q % N;
      if (b[src] !== mine) throw new Error("illegal move source");
      b[src] = 0;
      if (b[dst] !== 0 && !(b[dst] === oppStone && spec.capture === "replacement")) {
        throw new Error("illegal move destination");
      }
      b[dst] = mine;
      dest = dst;
    }
    if (!isDrop && action !== game.swapAction && (spec.capture === "custodian" || spec.capture === "flip")) {
      var captured = [];
      var capRays = game.axisRays[dest] || [];
      for (var d = 0; d < capRays.length; d++) {
        var run = [];
        for (var cri = 0; cri < capRays[d].length; cri++) {
          var cc = capRays[d][cri];
          if (b[cc] === oppStone) {
            run.push(cc);
          } else {
            if (b[cc] === mine && run.length > 0) {
              for (var r = 0; r < run.length; r++) captured.push(run[r]);
            }
            break;
          }
        }
      }
      for (var ci = 0; ci < captured.length; ci++) {
        var cell = captured[ci];
        if (spec.capture === "flip") { b[cell] = mine; flips++; }
        else { b[cell] = 0; removed++; }
        affected.push(cell);
      }
    }
    if (game.reserveEnabled && game.reserveCapture && !isDrop && action !== game.swapAction && spec.capture !== "flip") {
      var oppAfterCapture = 0;
      for (var oac0 = 0; oac0 < N; oac0++) if (b[oac0] === oppStone) oppAfterCapture++;
      var gainedRes = Math.max(0, oppCountBeforeC - oppAfterCapture);
      if (gainedRes > 0) {
        if (mover === 0) reserve0 += gainedRes;
        else reserve1 += gainedRes;
      }
    }

    var ply = state.ply + 1;
    var nextTurn = 1 - mover;
    var nextActionsLeft = 0;
    var nextTempoStage = 0;
    if (game.rs.mode === "tempo") {
      var wasPlacement = action < N;
      if (wasPlacement) {
        var probeMove = { board: b, turn: mover, ply: ply, result: null, history: [], passes: 0, tempoStage: 1 };
        var hasMovesT = spec.movement !== null && spec.movement !== undefined &&
          moveActions(game, spec, probeMove).length > 0;
        if (hasMovesT) { nextTurn = mover; nextTempoStage = 1; }
        else { nextTurn = 1 - mover; nextTempoStage = 0; }
      } else {
        nextTurn = 1 - mover;
        nextTempoStage = 0;
      }
    } else if (game.actionPoints > 1) {
      var curLeftC = (state.actionsLeft || 0) > 0 ? state.actionsLeft : game.actionPoints;
      var leftAfterC = curLeftC - 1;
      if (leftAfterC > 0) {
        nextTurn = mover;
        nextActionsLeft = leftAfterC;
      } else {
        nextTurn = 1 - mover;
        nextActionsLeft = game.actionPoints;
      }
    }
    var oppCountAfterC = 0;
    for (var oac = 0; oac < N; oac++) if (b[oac] === oppStone) oppCountAfterC++;
    var nextChain = -1;
    if (
      game.chainCapture && action >= N && action < game.swapAction &&
      oppCountAfterC < oppCountBeforeC
    ) {
      var chainProbe = {
        board: b, turn: mover, ply: ply, result: null, history: [], passes: 0,
        actionsLeft: nextActionsLeft, reserve0: reserve0, reserve1: reserve1,
        chainCell: dest
      };
      if (legalActions(game, chainProbe).length > 0) {
        nextTurn = mover;
        nextActionsLeft = 0;
        nextChain = dest;
      }
    }
    var history = state.history.concat([
      game.chainCapture ? positionKey(b, nextTurn, null, null, null, null, nextChain)
        : (game.reserveEnabled ? positionKey(b, nextTurn, null, null, reserve0, reserve1)
        : (game.rs.mode === "tempo" ? positionKey(b, nextTurn, null, nextTempoStage)
        : (game.actionPoints > 1 ? positionKey(b, nextTurn, nextActionsLeft) : positionKey(b, nextTurn))))
    ]);
    var result = null;
    var winCells = [];
    if (isObjectiveWinType(spec.win_type)) {
      if (hasWin(game, b, mover, null, mover, ply, { board: b, phase: state.phase || 0, phasePlies: state.phasePlies || 0 })) {
        result = spec.misere ? opp : mover;
        winCells = winningCells(game, b, mover);
      }
    }
    if (result === null) {
      var full = isFull(game, b);
      var key = history[history.length - 1];
      var rep = countOccurrences(history, key) >= 3;
      if (isScoreWinType(game.rs.win_type)) {
        var probeM = { board: b, turn: nextTurn, ply: ply, result: null, history: history, actionsLeft: nextActionsLeft, passes: 0, tempoStage: nextTempoStage, reserve0: reserve0, reserve1: reserve1, chainCell: nextChain };
        if (full || ply >= game.maxTurns || rep || legalActions(game, probeM).length === 0) {
          result = majorityWinner(game, b);
        }
      } else {
        if (ply >= game.maxTurns || rep) {
          result = "draw";
        } else {
          var probe = { board: b, turn: nextTurn, ply: ply, result: null, history: history, actionsLeft: nextActionsLeft, passes: 0, tempoStage: nextTempoStage, reserve0: reserve0, reserve1: reserve1, chainCell: nextChain };
          if (legalActions(game, probe).length === 0) {
            if (full && !game.hasMovement) result = "draw";
            else result = mover;
          }
        }
      }
    }
    var outC = {
      board: b, turn: nextTurn, ply: ply, result: result, history: history,
      passes: state.passes || 0,
      actionsLeft: result === null ? (game.actionPoints > 1 ? nextActionsLeft : 0) : 0,
      phase: state.phase || 0, phasePlies: state.phasePlies || 0,
      tempoStage: result === null ? nextTempoStage : 0,
      reserve0: reserve0, reserve1: reserve1, chainCell: result === null ? nextChain : -1,
      lastMove: action === game.swapAction ? null : dest,
      lastAction: action, lastAffected: affected,
      lastFlips: flips, lastRemoved: removed,
      winningCells: winCells
    };
    return applyPhaseAfter(game, outC, mover, oppCountAfterC < oppCountBeforeC);
  }

  // ---- small generic heuristic bot ---------------------------------------

  function evalForPlayer(game, b, player, captureBonus) {
    var spec = game.specs[player], opp = 1 - player;
    var mine = player + 1, theirs = opp + 1;
    var score = 0;
    if (game.goMode) {
      var sc = goAreaScores(game, b);
      var meScore = player === 0 ? sc[0] : sc[1] + game.komi;
      var oppScore = player === 0 ? sc[1] + game.komi : sc[0];
      return (meScore - oppScore) * 10 + captureBonus;
    }
    if (spec.win_type === "line") {
      var ownWins = game.windows[player];
      for (var i = 0; i < ownWins.length; i++) {
        var own = 0, other = 0;
        for (var j = 0; j < ownWins[i].length; j++) {
          if (b[ownWins[i][j]] === mine) own++;
          else if (b[ownWins[i][j]] === theirs) other++;
        }
        if (other === 0) score += SHAPE[own] || 0;
        else if (own > 0) score += 0.2 * (own - other);
      }
      var oppWins = game.windows[opp];
      for (var k = 0; k < oppWins.length; k++) {
        var o2 = 0, t2 = 0;
        for (var m = 0; m < oppWins[k].length; m++) {
          if (b[oppWins[k][m]] === theirs) o2++;
          else if (b[oppWins[k][m]] === mine) t2++;
        }
        if (t2 === 0) score -= (SHAPE[o2] || 0) * 1.05;
        else if (o2 > 0) score -= 0.2 * (o2 - t2);
      }
    } else if (spec.win_type === "goal") {
      var gc = spec.goal_cells || [];
      for (var gj = 0; gj < gc.length; gj++) {
        var gcell = Number(gc[gj]);
        if (b[gcell] === mine) score += 20;
        else if (b[gcell] === theirs) score -= 22;
      }
    } else if (spec.win_type === "connect") {
      var W = game.W, H = game.H;
      for (var c = 0; c < game.N; c++) {
        if (b[c] !== mine && b[c] !== theirs) continue;
        var row = Math.floor(c / W), col = c % W;
        var prog = player === 0 ? (row + 1) / H : (col + 1) / W;
        var val = 1 + prog * 3;
        if (player === 0 ? (row === 0 || row === H - 1) : (col === 0 || col === W - 1)) val += 1.5;
        if (b[c] === mine) score += val;
        else score -= val * 1.05;
      }
    } else if (spec.win_type === "territory") {
      for (var rgi = 0; rgi < game.regions.length; rgi++) {
        var regB = game.regions[rgi] || [];
        var mcount = 0, tcount = 0;
        for (var rgi2 = 0; rgi2 < regB.length; rgi2++) {
          if (b[regB[rgi2]] === mine) mcount++;
          else if (b[regB[rgi2]] === theirs) tcount++;
        }
        if (mcount > tcount) score += 8 * regB.length;
        else if (tcount > mcount) score -= 8.4 * regB.length;
      }
    } else {
      var cMine = 0, cTheirs = 0;
      for (var c = 0; c < game.N; c++) {
        if (b[c] === mine) cMine++;
        else if (b[c] === theirs) cTheirs++;
      }
      score += (cMine - cTheirs) * (spec.win_type === "majority" ? 30 : 2);
    }
    return score + captureBonus * 3;
  }

  function chooseBotMove(game, state) {
    if (state.result !== null) return null;
    var actions = legalActions(game, state);
    if (actions.length === 0) return null;
    if (actions.length === 1) return actions[0];
    var root = state.turn, opp = 1 - root;
    if (actions.length > 220) {
      // keep huge action spaces responsive: sample a subset
      actions = actions.slice();
      for (var si = actions.length - 1; si > 0; si--) {
        var sj = Math.floor(Math.random() * (si + 1));
        var tmp = actions[si]; actions[si] = actions[sj]; actions[sj] = tmp;
      }
      actions = actions.slice(0, 160);
    }
    var best = actions[0], bestScore = -Infinity;
    for (var i = 0; i < actions.length; i++) {
      var a = actions[i];
      var ns = applyAction(game, state, a);
      var score;
      if (ns.result === root) score = 1e9;
      else if (ns.result === "draw") score = 0;
      else if (ns.result === opp) score = -1e9;
      else {
        var oppActions = legalActions(game, ns);
        var oppCanWin = false;
        if (oppActions.length <= 220) {
          for (var oi = 0; oi < oppActions.length; oi++) {
            var ons = applyAction(game, ns, oppActions[oi]);
            if (ons.result === opp) { oppCanWin = true; break; }
          }
        }
        if (oppCanWin) {
          score = -1e6;
        } else {
          score = evalForPlayer(game, ns.board, root, ns.lastFlips + ns.lastRemoved);
        }
      }
      score += (Math.random() - 0.5) * 0.02;
      if (score > bestScore) { bestScore = score; best = a; }
      if (bestScore >= 1e9 - 1) break;
    }
    return best;
  }

  root.AutogamerPlay = {
    createGame: createGame,
    createState: createState,
    legalActions: legalActions,
    applyAction: applyAction,
    decodeAction: decodeAction,
    chooseBotMove: chooseBotMove,
    cellName: cellName
  };
})(typeof window !== "undefined" ? window : globalThis);
"""


PLAY_MODEL_JS = r"""
(function (root) {
  "use strict";
  var P = root.AutogamerPlay;

  function linear(vec, weight, bias) {
    var out = new Array(weight.length);
    for (var o = 0; o < weight.length; o++) {
      var row = weight[o];
      var s = bias ? bias[o] : 0;
      for (var i = 0; i < row.length; i++) s += row[i] * vec[i];
      out[o] = s;
    }
    return out;
  }

  function conv3(a, weight, bias, w, h, cin, cout) {
    var plane = w * h;
    var out = new Float32Array(cout * plane);
    for (var o = 0; o < cout; o++) {
      var wo = weight[o];
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          var s = bias[o];
          for (var ci = 0; ci < cin; ci++) {
            var wc = wo[ci], ai = ci * plane;
            for (var ky = 0; ky < 3; ky++) {
              var yy = y + ky - 1;
              if (yy < 0 || yy >= h) continue;
              for (var kx = 0; kx < 3; kx++) {
                var xx = x + kx - 1;
                if (xx < 0 || xx >= w) continue;
                s += wc[ky][kx] * a[ai + yy * w + xx];
              }
            }
          }
          out[o * plane + y * w + x] = s;
        }
      }
    }
    return out;
  }

  function reluInPlace(a) {
    for (var i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0;
    return a;
  }

  // Mirrors autogamer/learn/features.py: board planes plus scalar features
  // from the perspective of the player to move.
  function buildFeatures(model, game, state) {
    var info = model.features, turn = state.turn;
    var w = game.W, h = game.H, n = w * h;
    if (w !== info.width || h !== info.height) throw new Error("model board size mismatch");
    var channels = info.channels;
    var x = new Float32Array(channels * n);
    var own = turn + 1, opp = 2 - turn;
    var c, v, ti;
    if (game.pieceMode) {
      for (c = 0; c < n; c++) {
        v = state.board[c];
        if (v !== 1 && v !== 2) continue;
        ti = (state.pieceType && state.pieceType[c] !== undefined) ? state.pieceType[c] : 0;
        if (ti < 0 || ti >= info.piece_count) continue;
        x[((v === own ? 2 * ti : 2 * ti + 1) * n) + c] = 1;
      }
    } else {
      for (c = 0; c < n; c++) {
        v = state.board[c];
        if (v === own) x[c] = 1;
        else if (v === opp) x[n + c] = 1;
      }
    }
    var blockedIdx = 2 * info.piece_count;
    var emptyIdx = blockedIdx + 1;
    var seatIdx = blockedIdx + 2;
    for (c = 0; c < n; c++) {
      var blocked = game.blocked[c] ? 1 : 0;
      x[blockedIdx * n + c] = blocked;
      x[emptyIdx * n + c] = (state.board[c] === 0 && !blocked) ? 1 : 0;
      x[seatIdx * n + c] = turn === 0 ? 1 : 0;
    }
    if (info.has_resources) {
      var resStart = 2 * info.piece_count + 3;
      var fillResources = function (owner, uses, cds, base) {
        for (var rc = 0; rc < n; rc++) {
          if (state.board[rc] !== owner + 1) continue;
          var rt = state.pieceType ? state.pieceType[rc] : -1;
          if (rt < 0) continue;
          var u = (uses && uses[rc] !== undefined) ? uses[rc] : -1;
          var cd = (cds && cds[rc] !== undefined) ? cds[rc] : 0;
          var unavailable = cd > 0 || (u >= 0 && u <= 0);
          var cdCfg = Number(info.piece_cooldowns[rt] || 0);
          var uCfg = Number(info.piece_max_uses[rt] || 0);
          var cdNorm = cd > 0 ? Math.min(1, cd / Math.max(1, cdCfg + 1)) : 0;
          var pressure = (uCfg > 0 && u >= 0)
            ? Math.max(0, Math.min(1, 1 - u / Math.max(1, uCfg)))
            : 0;
          var activity = Math.max(cdNorm, pressure);
          if (unavailable) x[base * n + rc] = 1;
          x[(base + 1) * n + rc] = activity;
        }
      };
      if (turn === 0) {
        fillResources(0, state.uses0, state.cooldown0, resStart);
        fillResources(1, state.uses1, state.cooldown1, resStart + 2);
      } else {
        fillResources(1, state.uses1, state.cooldown1, resStart);
        fillResources(0, state.uses0, state.cooldown0, resStart + 2);
      }
    }
    var scalars = new Float32Array(info.scalar_dim);
    var ownCount = 0, oppCount = 0;
    for (c = 0; c < n; c++) {
      if (state.board[c] === own) ownCount++;
      else if (state.board[c] === opp) oppCount++;
    }
    scalars[0] = ownCount / n;
    scalars[1] = oppCount / n;
    scalars[2] = state.ply / Math.max(1, info.max_turns);
    for (var ci = 0; ci < info.context.length; ci++) scalars[3 + ci] = info.context[ci];
    var idx = 3 + info.context.length;
    if (info.action_points > 1) {
      scalars[idx++] = Number(state.actionsLeft || 0) / Math.max(1, info.action_points);
    }
    if (info.phase_count > 1) {
      scalars[idx++] = Number(state.phase || 0) / Math.max(1, info.phase_count - 1);
      scalars[idx++] = Math.min(1, Number(state.phasePlies || 0) / 20);
    }
    if (info.tempo_mode) {
      scalars[idx++] = Number(state.tempoStage || 0);
    }
    if (info.reserve) {
      var ri = info.reserve_initial || [0, 0];
      var rDenom = Math.max(1, Number(ri[0] || 0), Number(ri[1] || 0), 4);
      var ownR = turn === 0 ? Number(state.reserve0 || 0) : Number(state.reserve1 || 0);
      var oppR = turn === 0 ? Number(state.reserve1 || 0) : Number(state.reserve0 || 0);
      scalars[idx++] = ownR / rDenom;
      scalars[idx++] = oppR / rDenom;
    }
    if (info.chain_capture) {
      scalars[idx++] = Number(state.chainCell || -1) >= 0 ? 1 : 0;
    }
    if (info.topology && info.topology !== "square") {
      scalars[idx++] = info.topology === "hex" ? 1 : 0;
      scalars[idx++] = info.topology === "graph" ? 1 : 0;
    }
    return { x: x, scalars: scalars };
  }

  function predict(model, game, state) {
    var feat = buildFeatures(model, game, state);
    var x = feat.x, scalars = feat.scalars;
    var cfg = model.config, wgt = model.weights;
    var W = cfg.width, H = cfg.height, N = W * H, D = cfg.emb, C = cfg.channels;
    var a = conv3(x, wgt["encoder.0.weight"], wgt["encoder.0.bias"], W, H, cfg.in_channels, C);
    reluInPlace(a);
    a = conv3(a, wgt["encoder.2.weight"], wgt["encoder.2.bias"], W, H, C, C);
    reluInPlace(a);
    var ctx = linear(scalars, wgt["context_proj.weight"], wgt["context_proj.bias"]);
    var emb = new Array(N);
    var cellVec = new Array(C);
    for (var n = 0; n < N; n++) {
      for (var c = 0; c < C; c++) cellVec[c] = a[c * N + n];
      var e = linear(cellVec, wgt["cell_proj.weight"], wgt["cell_proj.bias"]);
      for (var d = 0; d < D; d++) e[d] += ctx[d];
      emb[n] = e;
    }
    var place = new Array(N), q = new Array(N), k = new Array(N);
    var srcBias = new Array(N), dstBias = new Array(N);
    for (n = 0; n < N; n++) {
      var en = emb[n];
      place[n] = linear(en, wgt["place_head.weight"], wgt["place_head.bias"])[0];
      q[n] = linear(en, wgt["q_proj.weight"], null);
      k[n] = linear(en, wgt["k_proj.weight"], null);
      srcBias[n] = linear(en, wgt["src_bias.weight"], wgt["src_bias.bias"])[0];
      dstBias[n] = linear(en, wgt["dst_bias.weight"], wgt["dst_bias.bias"])[0];
    }
    var typeBias = wgt["type_bias"];
    var logits = new Float32Array(N + N * N + 1);
    var scale = 1 / Math.sqrt(cfg.qk_dim);
    for (var s = 0; s < N; s++) {
      logits[s] = place[s] + typeBias[0];
      var qs = q[s];
      for (var t = 0; t < N; t++) {
        var kt = k[t], dot = 0;
        for (var z = 0; z < cfg.qk_dim; z++) dot += qs[z] * kt[z];
        logits[N + s * N + t] = dot * scale + srcBias[s] + dstBias[t] + typeBias[1];
      }
    }
    logits[N + N * N] = typeBias[2];
    var pooled = new Array(D);
    for (d = 0; d < D; d++) pooled[d] = 0;
    for (n = 0; n < N; n++) {
      for (d = 0; d < D; d++) pooled[d] += emb[n][d];
    }
    for (d = 0; d < D; d++) pooled[d] /= N;
    var vinput = pooled.slice();
    for (var si = 0; si < scalars.length; si++) vinput.push(scalars[si]);
    var vh = linear(vinput, wgt["value_head.0.weight"], wgt["value_head.0.bias"]);
    reluInPlace(vh);
    var value = Math.tanh(linear(vh, wgt["value_head.2.weight"], wgt["value_head.2.bias"])[0]);
    return { logits: logits, value: value, x: x, scalars: scalars };
  }

  function create(payload) {
    if (!payload || payload.format !== "autogamer.play-model" || payload.version !== 1) {
      throw new Error("unsupported play model payload");
    }
    return {
      config: payload.model_config,
      features: payload.features,
      weights: payload.weights,
      meta: { label: payload.label || "", seed: payload.seed, programHash: payload.program_hash }
    };
  }

  function chooseAction(model, game, state) {
    if (state.result !== null) return null;
    var legal = P.legalActions(game, state);
    if (legal.length === 0) return null;
    if (legal.length === 1) return legal[0];
    var logits = predict(model, game, state).logits;
    var sorted = legal.slice().sort(function (a, b) { return a - b; });
    var best = sorted[0], bestVal = logits[best];
    for (var i = 1; i < sorted.length; i++) {
      var val = logits[sorted[i]];
      if (val > bestVal) { bestVal = val; best = sorted[i]; }
    }
    return best;
  }

  root.AutogamerModel = {
    create: create,
    features: buildFeatures,
    predict: predict,
    chooseAction: chooseAction
  };
})(typeof window !== "undefined" ? window : globalThis);
"""


PLAY_APP_JS = r"""
(function () {
  "use strict";
  var P = window.AutogamerPlay;
  var M = window.AutogamerModel;
  var MODEL = window.__PLAY_MODEL__ ? M.create(window.__PLAY_MODEL__) : null;
  var PROGRAM = window.__RULE_PROGRAM__;
  var PROGRAM_HASH = document.getElementById("programHash").textContent;
  var game = P.createGame(PROGRAM);
  var HUMAN = 0, BOT = 1;
  var STORAGE_KEY = "autogamer-play-scores:" + PROGRAM_HASH;

  var els = {
    board: document.getElementById("board"),
    turnBadge: document.getElementById("turnBadge"),
    turnDisc: document.getElementById("turnDisc"),
    turnText: document.getElementById("turnText"),
    moveCount: document.getElementById("moveCount"),
    newGameBtn: document.getElementById("newGameBtn"),
    undoBtn: document.getElementById("undoBtn"),
    swapBtn: document.getElementById("swapBtn"),
    modeSelect: document.getElementById("modeSelect"),
    modeNote: document.getElementById("modeNote"),
    scoreX: document.getElementById("scoreX"),
    scoreO: document.getElementById("scoreO"),
    scoreD: document.getElementById("scoreD"),
    moveLog: document.getElementById("moveLog"),
    emptyLog: document.getElementById("emptyLog"),
    ratingEnjoyment: document.getElementById("ratingEnjoyment"),
    ratingFairness: document.getElementById("ratingFairness"),
    ratingVerdict: document.getElementById("ratingVerdict"),
    ratingAgain: document.getElementById("ratingAgain"),
    ratingComment: document.getElementById("ratingComment"),
    saveRatingBtn: document.getElementById("saveRatingBtn"),
    exportRatingBtn: document.getElementById("exportRatingBtn"),
    ratingStatus: document.getElementById("ratingStatus")
  };
  var RATING_KEY = "autogamer-play-rating:" + PROGRAM_HASH;

  var mode = MODEL ? "model" : "bot";
  var state = P.createState(game);
  var history = [];
  var moves = [];
  var scores = loadScores();
  var resultRecorded = false;
  var botThinking = false;
  var botTimer = null;
  var botToken = 0;
  var selected = null;
  var cells = [];
  var PHASE_NOTE = game.rs.mode === "place_then_move"
    ? " Placement comes first; stones can only be moved once no placement is legal."
    : (game.rs.mode === "tempo"
      ? " Each turn: place a stone first, then move one of your stones if a legal move exists."
      : "");
  var NOTE_BOT = "You play X. The bot plays O with a small built-in heuristic — not the trained model. Click a highlighted stone to see where it can move." + PHASE_NOTE;
  var NOTE_HUMAN = "Pass and play: X and O take turns on this device. Select one of your stones to move it, or click a highlighted square to place." + PHASE_NOTE;
  var MODEL_LABEL = MODEL && MODEL.meta && MODEL.meta.label ? MODEL.meta.label : "trained model";
  var NOTE_MODEL = MODEL
    ? "You play X. The bot plays O with the trained policy (" + MODEL_LABEL + "). Click a highlighted stone to see where it can move." + PHASE_NOTE
    : NOTE_BOT;

  function noteForMode(m) {
    if (m === "model" && MODEL) return NOTE_MODEL;
    if (m === "human") return NOTE_HUMAN;
    return NOTE_BOT;
  }

  function isBotTurn() {
    return (mode === "bot" || mode === "model") && state.turn === BOT;
  }

  function loadScores() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) {
        var o = JSON.parse(raw);
        if (o && Number.isFinite(o.x) && o.x >= 0 && Number.isFinite(o.o) && o.o >= 0 && Number.isFinite(o.draws) && o.draws >= 0) {
          return { x: Math.floor(o.x), o: Math.floor(o.o), draws: Math.floor(o.draws) };
        }
      }
    } catch (e) { /* file:// localStorage may be unavailable */ }
    return { x: 0, o: 0, draws: 0 };
  }

  function persistScores() {
    try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(scores)); } catch (e) { /* ignore */ }
  }

  function loadRating() {
    try {
      var raw = window.localStorage.getItem(RATING_KEY);
      if (raw) {
        var o = JSON.parse(raw);
        if (o && typeof o === "object") return o;
      }
    } catch (e) { /* ignore */ }
    return null;
  }

  function currentRating() {
    var enjoyment = els.ratingEnjoyment.value === "" ? null : Number(els.ratingEnjoyment.value);
    if (enjoyment !== null && !Number.isFinite(enjoyment)) enjoyment = null;
    return {
      program_hash: PROGRAM_HASH,
      enjoyment: enjoyment,
      would_play_again: !!els.ratingAgain.checked,
      fairness: els.ratingFairness.value || null,
      verdict: els.ratingVerdict.value || null,
      comment: (els.ratingComment.value || "").trim(),
      updated_at: new Date().toISOString()
    };
  }

  function persistRating() {
    var payload = currentRating();
    try { window.localStorage.setItem(RATING_KEY, JSON.stringify(payload)); } catch (e) { /* ignore */ }
    if (els.ratingStatus) {
      els.ratingStatus.textContent = "Saved locally. Export JSON and import it with `autogamer rate <run> --import`.";
    }
    return payload;
  }

  function restoreRating() {
    var saved = loadRating();
    if (!saved) return;
    if (els.ratingEnjoyment && saved.enjoyment !== null && saved.enjoyment !== undefined) {
      els.ratingEnjoyment.value = String(saved.enjoyment);
    }
    if (els.ratingFairness && saved.fairness) els.ratingFairness.value = saved.fairness;
    if (els.ratingVerdict && saved.verdict) els.ratingVerdict.value = saved.verdict;
    if (els.ratingAgain) els.ratingAgain.checked = !!saved.would_play_again;
    if (els.ratingComment && saved.comment) els.ratingComment.value = saved.comment;
    if (els.ratingStatus) els.ratingStatus.textContent = "Loaded your saved rating for this program.";
  }

  function exportRating() {
    var payload = persistRating();
    var blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = "rating-" + PROGRAM_HASH + ".json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function buildBoard() {
    els.board.innerHTML = "";
    els.board.classList.remove("board-topology-square", "board-topology-hex", "board-topology-graph");
    els.board.classList.add("board-topology-" + (game.topology || "square"));
    els.board.style.gridTemplateColumns = "repeat(" + game.W + ", minmax(0, 1fr))";
    if (game.topology === "graph" && document.createElementNS) {
      var NS = "http:" + "//www.w3.org/2000/svg";
      var svg = document.createElementNS(NS, "svg");
      svg.setAttribute("class", "edge-layer");
      svg.setAttribute("viewBox", "0 0 " + game.W + " " + game.H);
      svg.setAttribute("preserveAspectRatio", "none");
      for (var ei = 0; ei < game.edges.length; ei++) {
        var a = Number(game.edges[ei][0]), b = Number(game.edges[ei][1]);
        var line = document.createElementNS(NS, "line");
        line.setAttribute("x1", String((a % game.W) + 0.5));
        line.setAttribute("y1", String(Math.floor(a / game.W) + 0.5));
        line.setAttribute("x2", String((b % game.W) + 0.5));
        line.setAttribute("y2", String(Math.floor(b / game.W) + 0.5));
        line.setAttribute("stroke", "rgba(255,255,255,0.22)");
        line.setAttribute("stroke-width", "0.035");
        svg.appendChild(line);
      }
      els.board.appendChild(svg);
    }
    cells = [];
    for (var i = 0; i < game.N; i++) {
      (function (cell) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cell";
        btn.dataset.cell = String(cell);
        if (game.topology === "hex") {
          var row = Math.floor(cell / game.W);
          if (row % 2 === 1) btn.style.transform = "translateX(50%)";
        }
        btn.setAttribute("role", "gridcell");
        btn.addEventListener("click", function () { onCellClick(cell); });
        els.board.appendChild(btn);
        cells.push(btn);
      })(i);
    }
  }

  function recordResult(result) {
    if (result === 0) scores.x += 1;
    else if (result === 1) scores.o += 1;
    else scores.draws += 1;
    persistScores();
  }

  function unrecordResult(result) {
    if (result === 0) scores.x = Math.max(0, scores.x - 1);
    else if (result === 1) scores.o = Math.max(0, scores.o - 1);
    else scores.draws = Math.max(0, scores.draws - 1);
    persistScores();
  }

  function movesFrom(cell, legal) {
    var out = [];
    for (var i = 0; i < legal.length; i++) {
      var a = legal[i];
      if (a >= game.N && a < game.swapAction) {
        if (Math.floor((a - game.N) / game.N) === cell) out.push(a);
      }
    }
    return out;
  }

  function render() {
    var locked = state.result !== null || botThinking || isBotTurn();
    var legal = state.result === null ? P.legalActions(game, state) : [];
    var legalSet = {};
    for (var li = 0; li < legal.length; li++) legalSet[legal[li]] = true;

    els.board.classList.toggle("locked", locked);
    els.board.classList.toggle("turn-x", state.result === null && state.turn === 0 && !botThinking);
    els.board.classList.toggle("turn-o", state.result === null && state.turn === 1 && !botThinking);

    var affectedSet = {};
    for (var af = 0; af < state.lastAffected.length; af++) affectedSet[state.lastAffected[af]] = true;
    var winSet = {};
    for (var wi = 0; wi < state.winningCells.length; wi++) winSet[state.winningCells[wi]] = true;

    for (var i = 0; i < game.N; i++) {
      var cell = cells[i];
      var v = state.board[i];
      cell.className = "cell";
      var label = P.cellName(game, i);
      if (game.regionCells && game.regionCells.indexOf(i) >= 0) {
        cell.classList.add("region");
        label += ", region cell";
      }
      if (game.goalCells && game.goalCells.indexOf(i) >= 0) {
        cell.classList.add("goal");
        label += ", goal cell";
      }
      if (game.blocked[i]) {
        cell.classList.add("blocked");
        label += ", blocked";
      } else if (v === 1) {
        cell.classList.add("filled", "x");
        label += ", X";
      } else if (v === 2) {
        cell.classList.add("filled", "o");
        label += ", O";
      } else {
        cell.classList.add("empty");
        label += ", empty";
      }
      var pieceLetter = null;
      if ((v === 1 || v === 2) && game.pieceMode && state.pieceType) {
        var pti = state.pieceType[i];
        if (pti >= 0 && pti < game.pieceIds.length) {
          pieceLetter = game.pieceIds[pti];
          label += " " + pieceLetter;
        }
        var pOwner = v === 1 ? 0 : 1;
        var uArr = pOwner === 0 ? state.uses0 : state.uses1;
        var cArr = pOwner === 0 ? state.cooldown0 : state.cooldown1;
        if (uArr && uArr[i] >= 0) label += ", uses left " + uArr[i];
        if (cArr && cArr[i] > 0) {
          label += ", resting " + cArr[i];
          cell.classList.add("resting");
        }
      }
      if (i === state.lastMove) cell.classList.add("last-move");
      if (winSet[i]) cell.classList.add("win");
      if (affectedSet[i]) cell.classList.add("affected");
      if (!locked && !game.blocked[i]) {
        if (legalSet[i]) cell.classList.add("placeable");
        if (v === state.turn + 1 && movesFrom(i, legal).length > 0) cell.classList.add("movable");
        if (i === selected) cell.classList.add("selected");
        if (selected !== null && legalSet[game.N + selected * game.N + i]) cell.classList.add("target");
      }
      cell.disabled = locked || game.blocked[i];
      cell.setAttribute("aria-label", label);
      cell.textContent = "";
      if (v === 1 || v === 2) {
        var disc = document.createElement("span");
        disc.className = "disc " + (v === 1 ? "x" : "o") + (affectedSet[i] ? " flipped" : "") + (pieceLetter !== null ? " piece" : "");
        if (pieceLetter !== null) disc.textContent = pieceLetter;
        cell.appendChild(disc);
      }
    }

    var discClass, text;
    var finished = state.result !== null;
    if (state.result === 0) { discClass = "x"; text = "X wins!"; }
    else if (state.result === 1) { discClass = "o"; text = "O wins!"; }
    else if (state.result === "draw") { discClass = "draw"; text = "Draw"; }
    else if (botThinking) { discClass = "o"; text = "O is thinking…"; }
    else {
      discClass = state.turn === 0 ? "x" : "o";
      text = (state.turn === 0 ? "X" : "O") + " to move";
      if (game.phaseCount > 1) text += " · phase " + ((state.phase || 0) + 1) + " / " + game.phaseCount;
      if (game.rs.mode === "place_then_move") {
        var hasPlace = false, hasMove = false;
        for (var ph = 0; ph < legal.length; ph++) {
          if (legal[ph] < game.N) hasPlace = true;
          else if (legal[ph] < game.swapAction) hasMove = true;
        }
        if (hasPlace) text += " · placement phase";
        else if (hasMove) text += " · movement phase";
      } else if (game.rs.mode === "tempo") {
        text += (state.tempoStage || 0) === 1 ? " · movement step" : " · placement step";
      }
      if (selected !== null) text += " · choose a destination";
    }
    els.turnDisc.className = "disc small " + discClass;
    els.turnText.textContent = text;
    els.turnBadge.classList.toggle("win", finished && state.result !== "draw");
    els.turnBadge.classList.toggle("draw", state.result === "draw");
    els.moveCount.textContent = "Move " + state.ply + " / " + game.maxTurns;

    var specialAction = game.goMode ? game.passAction : game.swapAction;
    var specialLegal = state.result === null && !locked && !!legalSet[specialAction];
    els.swapBtn.hidden = !specialLegal;
    els.swapBtn.textContent = game.actionPoints > 1 ? "End turn" : (game.goMode ? "Pass" : "Swap sides (pie rule)");
    els.undoBtn.disabled = botThinking || history.length === 0;
    els.scoreX.textContent = String(scores.x);
    els.scoreO.textContent = String(scores.o);
    els.scoreD.textContent = String(scores.draws);
    renderMoveLog();
  }

  function renderMoveLog() {
    els.moveLog.textContent = "";
    els.emptyLog.hidden = moves.length > 0;
    for (var i = 0; i < moves.length; i++) {
      var m = moves[i];
      var li = document.createElement("li");
      var num = document.createElement("span");
      num.className = "num";
      num.textContent = String(i + 1).padStart(2, "0");
      var disc = document.createElement("span");
      disc.className = "disc tiny " + (m.player === 0 ? "x" : "o");
      var desc = document.createElement("span");
      desc.className = "coord";
      var d = P.decodeAction(game, m.action);
      if (d.kind === "place") desc.textContent = P.cellName(game, d.cell);
      else if (d.kind === "move") desc.textContent = P.cellName(game, d.from) + "→" + P.cellName(game, d.to);
      else if (d.kind === "pass") desc.textContent = "pass";
      else desc.textContent = "swap";
      li.appendChild(num);
      li.appendChild(disc);
      li.appendChild(desc);
      if (m.flips > 0 || m.removed > 0) {
        var extra = document.createElement("span");
        extra.className = "flips";
        extra.textContent = m.flips > 0 ? "flip " + m.flips : (game.goMode || game.pieceMode ? "capture " : "remove ") + m.removed;
        li.appendChild(extra);
      }
      els.moveLog.appendChild(li);
    }
    if (moves.length > 0) els.moveLog.scrollTop = els.moveLog.scrollHeight;
  }

  function scheduleBot() {
    botThinking = true;
    var token = ++botToken;
    botTimer = window.setTimeout(function () {
      if (token !== botToken) return;
      botTimer = null;
      botThinking = false;
      var action;
      try {
        if (mode === "model" && MODEL) action = M.chooseAction(MODEL, game, state);
        else action = P.chooseBotMove(game, state);
      } catch (e) {
        try { action = P.chooseBotMove(game, state); } catch (e2) { action = null; }
      }
      if (action === null) { render(); return; }
      makeMove(action);
    }, 420);
  }

  function clearBotTimer() {
    botToken++;
    botThinking = false;
    if (botTimer !== null) {
      window.clearTimeout(botTimer);
      botTimer = null;
    }
  }

  function makeMove(action) {
    history.push(state);
    var mover = state.turn;
    var next = P.applyAction(game, state, action);
    moves.push({ action: action, player: mover, flips: next.lastFlips, removed: next.lastRemoved });
    state = next;
    selected = null;
    if (state.result !== null && !resultRecorded) {
      recordResult(state.result);
      resultRecorded = true;
    }
    if (state.result === null && isBotTurn()) scheduleBot();
    render();
  }

  function onCellClick(cell) {
    if (state.result !== null || botThinking) return;
    if (isBotTurn()) return;
    var legal = P.legalActions(game, state);
    if (selected !== null) {
      var moveAction = game.N + selected * game.N + cell;
      if (legal.indexOf(moveAction) !== -1) { makeMove(moveAction); return; }
    }
    if (legal.indexOf(cell) !== -1) { makeMove(cell); return; }
    if (movesFrom(cell, legal).length > 0) {
      selected = cell;
      render();
      return;
    }
    if (selected !== null) { selected = null; render(); }
  }

  function onSwapClick() {
    if (state.result !== null || botThinking) return;
    if (isBotTurn()) return;
    var legal = P.legalActions(game, state);
    if (legal.indexOf(game.swapAction) !== -1) makeMove(game.swapAction);
  }

  function undo() {
    if (botThinking || history.length === 0) return;
    if (state.result !== null && resultRecorded) {
      unrecordResult(state.result);
      resultRecorded = false;
    }
    if (mode === "human") {
      state = history.pop();
      moves.pop();
    } else {
      while (history.length > 0) {
        var prev = history.pop();
        moves.pop();
        state = prev;
        if (state.turn === HUMAN) break;
      }
    }
    selected = null;
    render();
  }

  function newGame() {
    clearBotTimer();
    state = P.createState(game);
    history = [];
    moves = [];
    resultRecorded = false;
    selected = null;
    render();
  }

  function onModeChange() {
    mode = els.modeSelect.value;
    els.modeNote.textContent = noteForMode(mode);
    newGame();
  }

  buildBoard();
  els.newGameBtn.addEventListener("click", newGame);
  els.undoBtn.addEventListener("click", undo);
  els.swapBtn.addEventListener("click", onSwapClick);
  els.modeSelect.addEventListener("change", onModeChange);
  if (els.saveRatingBtn) els.saveRatingBtn.addEventListener("click", function () { persistRating(); });
  if (els.exportRatingBtn) els.exportRatingBtn.addEventListener("click", exportRating);
  els.modeNote.textContent = noteForMode(mode);
  restoreRating();
  render();
})();
"""


_CSS = r"""
:root {
  --bg: #0a1120;
  --panel: rgba(16, 27, 47, 0.82);
  --panel-2: rgba(255, 255, 255, 0.035);
  --line: rgba(148, 163, 184, 0.16);
  --line-strong: rgba(148, 163, 184, 0.28);
  --text: #e9eff9;
  --muted: #94a6c0;
  --faint: #6e809b;
  --x: #ff7b6c;
  --x-2: #cf463b;
  --o: #58cfff;
  --o-2: #2185c4;
  --gold: #ffd166;
  --green: #6ee7a8;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body { min-height: 100%; }
body {
  margin: 0;
  min-height: 100vh;
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
  background:
    radial-gradient(1100px 700px at 8% -10%, rgba(42, 82, 148, 0.55) 0%, transparent 58%),
    radial-gradient(900px 700px at 100% 0%, rgba(93, 46, 128, 0.34) 0%, transparent 55%),
    radial-gradient(900px 600px at 50% 120%, rgba(20, 90, 95, 0.25) 0%, transparent 60%),
    var(--bg);
}
.shell { max-width: 1120px; margin: 0 auto; padding: 28px 22px 34px; }
.topbar { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
h1 { margin: 0; font-size: clamp(1.85rem, 4vw, 2.7rem); line-height: 1.05; letter-spacing: -0.035em; font-weight: 800; }
h1 .accent { background: linear-gradient(90deg, var(--x) 10%, var(--gold) 90%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.subtitle { margin: 7px 0 0; color: var(--muted); font-size: 0.95rem; }
.program-chip { font-family: var(--mono); font-size: 0.7rem; color: var(--muted); border: 1px solid var(--line); background: rgba(255, 255, 255, 0.03); padding: 7px 11px; border-radius: 999px; max-width: 100%; overflow-wrap: anywhere; }
.layout { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(280px, 0.85fr); gap: 22px; align-items: start; }
.board-panel { background: var(--panel); border: 1px solid var(--line); border-radius: 22px; padding: 18px; box-shadow: 0 26px 60px rgba(0, 0, 0, 0.36); backdrop-filter: blur(12px); }
.status-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 14px; min-height: 38px; flex-wrap: wrap; }
.turn-badge { display: inline-flex; align-items: center; gap: 10px; padding: 7px 13px 7px 9px; border-radius: 999px; background: rgba(255, 255, 255, 0.04); border: 1px solid var(--line); font-weight: 650; letter-spacing: -0.01em; transition: border-color 0.2s, background 0.2s; }
.turn-badge.win { border-color: rgba(255, 209, 102, 0.55); background: rgba(255, 209, 102, 0.09); color: #fff2cf; }
.turn-badge.draw { border-color: var(--line-strong); color: var(--muted); }
.move-count { font-family: var(--mono); font-size: 0.78rem; color: var(--faint); white-space: nowrap; }
.board {
  display: grid;
  gap: clamp(6px, 1.1vw, 11px);
  padding: clamp(8px, 1.4vw, 14px);
  border-radius: 20px;
  border: 1px solid rgba(255, 255, 255, 0.07);
  background: radial-gradient(120% 100% at 20% 0%, rgba(255, 255, 255, 0.06) 0%, transparent 45%), linear-gradient(160deg, #172845 0%, #0e1a30 60%, #0b1528 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), inset 0 -10px 30px rgba(0, 0, 0, 0.25);
  --ghost: rgba(255, 255, 255, 0.2);
}
.board { position: relative; }
.board.turn-x { --ghost: rgba(255, 123, 108, 0.75); }
.board.turn-o { --ghost: rgba(88, 207, 255, 0.75); }
.board-topology-hex { padding-left: clamp(18px, 3vw, 32px); }
.board-topology-hex .cell { border-radius: 22%; }
.board-topology-graph .edge-layer { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 0; }
.board-topology-graph .cell { z-index: 1; }
.board-topology-graph .cell.blocked { visibility: hidden; }
.cell {
  position: relative; display: flex; align-items: center; justify-content: center;
  aspect-ratio: 1 / 1; width: 100%; min-width: 0; padding: 0;
  border: 1px solid rgba(255, 255, 255, 0.055); border-radius: clamp(10px, 1.8vw, 16px);
  background: rgba(255, 255, 255, 0.035); color: inherit; font: inherit; appearance: none;
  cursor: pointer; transition: background 0.16s ease, border-color 0.16s ease, transform 0.12s ease, box-shadow 0.16s ease;
}
.cell.filled { cursor: default; background: rgba(255, 255, 255, 0.045); }
.cell.goal { box-shadow: inset 0 0 0 2px rgba(255, 209, 102, 0.55); }
.cell.region { background-image: linear-gradient(135deg, rgba(117, 184, 255, 0.08), rgba(117, 184, 255, 0.02)); }
.cell.resting .disc { opacity: 0.55; filter: grayscale(0.35); }
.cell.blocked { background: repeating-linear-gradient(135deg, rgba(255, 255, 255, 0.045) 0 6px, rgba(255, 255, 255, 0.015) 6px 12px); cursor: default; border-color: rgba(255, 255, 255, 0.04); }
.cell.empty.placeable:hover, .cell.movable:hover { background: rgba(255, 255, 255, 0.085); border-color: rgba(255, 255, 255, 0.16); }
.board:not(.locked) .cell.placeable:active { transform: scale(0.97); }
.cell:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.cell:disabled { cursor: default; opacity: 1; }
.cell.empty.placeable::after {
  content: ""; position: absolute; width: 64%; aspect-ratio: 1 / 1; border-radius: 50%;
  background: var(--ghost); opacity: 0; transform: scale(0.85);
  transition: opacity 0.14s ease, transform 0.14s ease; pointer-events: none;
}
.board:not(.locked) .cell.empty.placeable:hover::after { opacity: 0.28; transform: scale(1); }
.cell.movable { box-shadow: inset 0 0 0 2px rgba(255, 209, 102, 0.28); }
.cell.selected { background: rgba(255, 209, 102, 0.13); box-shadow: inset 0 0 0 2px rgba(255, 209, 102, 0.75); }
.cell.target { background: rgba(110, 231, 168, 0.12); box-shadow: inset 0 0 0 2px rgba(110, 231, 168, 0.65); }
.disc { position: relative; display: block; width: 66%; aspect-ratio: 1 / 1; border-radius: 50%; flex: none; box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.45), inset 0 -4px 7px rgba(0, 0, 0, 0.32), 0 5px 10px rgba(0, 0, 0, 0.42); }
.disc.x { background: radial-gradient(circle at 35% 28%, #ffc0b6 0%, var(--x) 42%, var(--x-2) 100%); }
.disc.o { background: radial-gradient(circle at 35% 28%, #c4f1ff 0%, var(--o) 42%, var(--o-2) 100%); }
.disc.draw { background: radial-gradient(circle at 35% 28%, #dbe6f5 0%, #8fa2bd 50%, #55677f 100%); }
.disc.piece {
  width: 78%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: ui-serif, Georgia, "Times New Roman", serif;
  font-weight: 850;
  font-size: clamp(0.72rem, 1.65vw, 1.25rem);
  line-height: 1;
  color: rgba(10, 17, 32, 0.82);
  text-shadow: 0 1px 0 rgba(255, 255, 255, 0.28);
}
.disc.small { width: 18px; height: 18px; box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.4), 0 1px 3px rgba(0, 0, 0, 0.4); }
.disc.tiny { width: 12px; height: 12px; box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.35), 0 1px 2px rgba(0, 0, 0, 0.35); }
.cell.last-move .disc { box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.4), inset 0 1px 1px rgba(255, 255, 255, 0.45), inset 0 -4px 7px rgba(0, 0, 0, 0.32), 0 5px 10px rgba(0, 0, 0, 0.42); }
.cell.affected .disc { animation: flipIn 0.5s cubic-bezier(0.2, 0.8, 0.2, 1); }
.cell.affected.empty { background: rgba(255, 209, 102, 0.09); }
.cell.win .disc { animation: winPulse 1.15s ease-in-out infinite alternate; box-shadow: 0 0 0 3px var(--gold), 0 0 26px rgba(255, 209, 102, 0.62), inset 0 1px 1px rgba(255, 255, 255, 0.45), inset 0 -4px 7px rgba(0, 0, 0, 0.32); }
@keyframes winPulse { from { transform: scale(1); } to { transform: scale(1.07); } }
@keyframes flipIn { 0% { transform: rotateY(180deg) scale(0.55); filter: brightness(1.8); } 60% { transform: rotateY(0deg) scale(1.08); } 100% { transform: rotateY(0deg) scale(1); filter: brightness(1); } }
.controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 14px; }
.btn { appearance: none; border: 1px solid var(--line-strong); background: rgba(255, 255, 255, 0.05); color: var(--text); font: inherit; font-weight: 600; font-size: 0.88rem; padding: 9px 15px; border-radius: 11px; cursor: pointer; transition: background 0.15s, border-color 0.15s, transform 0.1s, opacity 0.15s; }
.btn:hover { background: rgba(255, 255, 255, 0.09); border-color: rgba(148, 163, 184, 0.45); }
.btn:active { transform: translateY(1px); }
.btn:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.btn.primary { border-color: rgba(255, 123, 108, 0.55); background: linear-gradient(180deg, rgba(255, 123, 108, 0.28), rgba(255, 123, 108, 0.14)); }
.btn.primary:hover { background: linear-gradient(180deg, rgba(255, 123, 108, 0.38), rgba(255, 123, 108, 0.2)); }
.btn:disabled { opacity: 0.38; cursor: default; transform: none; }
.btn[hidden] { display: none; }
.mode-select { display: inline-flex; align-items: center; gap: 8px; margin-left: auto; color: var(--muted); font-size: 0.82rem; }
select { appearance: none; border: 1px solid var(--line-strong); background-color: rgba(12, 22, 40, 0.95); color: var(--text); font: inherit; font-size: 0.84rem; font-weight: 600; padding: 8px 28px 8px 11px; border-radius: 10px; cursor: pointer; background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(135deg, var(--muted) 50%, transparent 50%); background-position: calc(100% - 15px) 50%, calc(100% - 10px) 50%; background-size: 5px 5px, 5px 5px; background-repeat: no-repeat; }
select:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.mode-note { margin: 11px 2px 0; color: var(--faint); font-size: 0.79rem; line-height: 1.45; }
.sidebar { display: flex; flex-direction: column; gap: 14px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 15px 16px; backdrop-filter: blur(12px); }
.card h2 { margin: 0 0 11px; font-size: 0.7rem; letter-spacing: 0.13em; text-transform: uppercase; color: var(--faint); font-weight: 700; }
.scores { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.score { display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 10px 6px 9px; border-radius: 12px; background: var(--panel-2); border: 1px solid rgba(255, 255, 255, 0.045); font-size: 0.7rem; color: var(--faint); }
.score strong { font-size: 1.35rem; line-height: 1.1; color: var(--text); font-variant-numeric: tabular-nums; }
.score.x strong { color: #ffb1a7; }
.score.o strong { color: #a5e6ff; }
.rules { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 9px; }
.rules li { color: var(--muted); font-size: 0.82rem; line-height: 1.5; padding-left: 13px; position: relative; }
.rules li::before { content: ""; position: absolute; left: 0; top: 0.55em; width: 5px; height: 5px; border-radius: 50%; background: var(--faint); }
.rules strong { color: var(--text); font-weight: 650; }
.move-log { margin: 0; padding: 0; list-style: none; display: flex; flex-direction: column; gap: 4px; max-height: 168px; overflow-y: auto; scrollbar-width: thin; scrollbar-color: rgba(148, 163, 184, 0.3) transparent; }
.move-log li { display: flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: 0.76rem; color: var(--muted); padding: 4px 6px; border-radius: 7px; }
.move-log li:last-child { background: rgba(255, 255, 255, 0.045); color: var(--text); }
.move-log .num { color: var(--faint); width: 2.1em; text-align: right; }
.move-log .coord { color: var(--text); font-weight: 650; }
.move-log .flips { margin-left: auto; color: var(--gold); font-size: 0.7rem; }
.empty-log { margin: 0; color: var(--faint); font-size: 0.8rem; }
.empty-log[hidden] { display: none; }
.footer { margin-top: 20px; color: var(--faint); font-size: 0.74rem; line-height: 1.6; text-align: center; }
.footer code { font-family: var(--mono); color: var(--muted); overflow-wrap: anywhere; }
.footer .hash { font-family: var(--mono); }
.rating-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.rating-grid label { display: flex; flex-direction: column; gap: 5px; color: var(--faint); font-size: 0.72rem; }
.rating-grid label.rating-check { flex-direction: row; align-items: center; gap: 7px; color: var(--muted); font-size: 0.78rem; align-self: end; padding-bottom: 7px; }
.rating-grid label.rating-check input { accent-color: var(--gold); }
.rating-grid select { width: 100%; padding-right: 24px; }
.rating-comment { width: 100%; margin-top: 9px; padding: 8px 10px; border-radius: 9px; border: 1px solid var(--line-strong); background: rgba(12, 22, 40, 0.8); color: var(--text); font: inherit; font-size: 0.8rem; }
.rating-comment:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.rating-actions { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
.rating-actions .btn { padding: 7px 12px; font-size: 0.8rem; }
.rating-status { margin: 9px 0 0; color: var(--faint); font-size: 0.72rem; line-height: 1.45; }
.program-block { margin-top: 12px; }
.program-block summary { cursor: pointer; color: var(--faint); font-size: 0.74rem; }
.program-block pre { margin: 8px 0 0; padding: 10px; background: rgba(8, 15, 28, 0.6); border: 1px solid var(--line); border-radius: 10px; overflow-x: auto; font-family: var(--mono); font-size: 0.68rem; line-height: 1.45; color: var(--muted); }
@media (max-width: 880px) {
  .layout { grid-template-columns: minmax(0, 1fr); }
  .sidebar { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); align-items: start; }
}
@media (max-width: 560px) {
  .shell { padding: 20px 12px 28px; }
  .board-panel { padding: 12px; border-radius: 18px; }
  .board { border-radius: 16px; gap: 6px; padding: 7px; }
  .cell { border-radius: 10px; }
  .status-row { margin-bottom: 10px; }
  .mode-select { margin-left: 0; width: 100%; justify-content: space-between; }
  .topbar { margin-bottom: 14px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; transition-duration: 0.01ms !important; }
}
"""


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>__TITLE__</title>
  <style>
__CSS__
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <div>
        <h1>Play <span class="accent">Rule Program</span></h1>
        <p class="subtitle">A playable page for a rule program from the autogamer run <strong>__RUN_NAME__</strong></p>
      </div>
      <div class="program-chip" title="Rule program summary">__SUMMARY__</div>
    </header>

    <section class="layout">
      <div class="board-panel">
        <div class="status-row">
          <div class="turn-badge" id="turnBadge" aria-live="polite">
            <span class="disc small x" id="turnDisc"></span>
            <span id="turnText">X to move</span>
          </div>
          <div class="move-count" id="moveCount">Move 0</div>
        </div>

        <div class="board turn-x" id="board" role="grid" aria-label="Game board"></div>

        <div class="controls">
          <button type="button" class="btn primary" id="newGameBtn">New game</button>
          <button type="button" class="btn" id="undoBtn" disabled>Undo</button>
          <button type="button" class="btn" id="swapBtn" hidden>Swap sides (pie rule)</button>
          <label class="mode-select" for="modeSelect">
            Opponent
            <select id="modeSelect">__OPPONENT_OPTIONS__</select>
          </label>
        </div>
        <p class="mode-note" id="modeNote">__MODE_NOTE__</p>
      </div>

      <aside class="sidebar">
        <div class="card">
          <h2>Score</h2>
          <div class="scores">
            <div class="score x"><span class="disc tiny x"></span><strong id="scoreX">0</strong><span>X wins</span></div>
            <div class="score o"><span class="disc tiny o"></span><strong id="scoreO">0</strong><span>O wins</span></div>
            <div class="score d"><span class="disc tiny draw"></span><strong id="scoreD">0</strong><span>draws</span></div>
          </div>
        </div>

        <div class="card">
          <h2>How to play</h2>
          <ul class="rules">__RULES_HTML__</ul>
          <details class="program-block">
            <summary>Rule program</summary>
            <pre>__PROGRAM_JSON__</pre>
          </details>
        </div>

        <div class="card">
          <h2>Moves</h2>
          <ol class="move-log" id="moveLog"></ol>
          <p class="empty-log" id="emptyLog">No moves yet.</p>
        </div>

        <div class="card" id="ratingCard">
          <h2>Rate this game</h2>
          <div class="rating-grid">
            <label>Enjoyment
              <select id="ratingEnjoyment">
                <option value="">—</option>
                <option value="1">1 · boring</option>
                <option value="2">2 · meh</option>
                <option value="3">3 · okay</option>
                <option value="4">4 · fun</option>
                <option value="5">5 · great</option>
              </select>
            </label>
            <label>Fairness
              <select id="ratingFairness">
                <option value="">—</option>
                <option value="balanced">Balanced</option>
                <option value="first">X too strong</option>
                <option value="second">O too strong</option>
              </select>
            </label>
            <label>Verdict
              <select id="ratingVerdict">
                <option value="">—</option>
                <option value="just_right">Just right</option>
                <option value="too_random">Too random</option>
                <option value="too_solved">Too solved</option>
                <option value="too_complex">Too complex</option>
              </select>
            </label>
            <label class="rating-check"><input type="checkbox" id="ratingAgain"> Would play again</label>
          </div>
          <input class="rating-comment" id="ratingComment" type="text" maxlength="500" placeholder="Notes (optional)">
          <div class="rating-actions">
            <button type="button" class="btn primary" id="saveRatingBtn">Save rating</button>
            <button type="button" class="btn" id="exportRatingBtn">Export JSON</button>
          </div>
          <p class="rating-status" id="ratingStatus">Ratings stay in this browser until you export them.</p>
        </div>
      </aside>
    </section>

    <footer class="footer">
      Autogamer · program <span class="hash" id="programHash">__HASH__</span> · <code>__SUMMARY__</code>
    </footer>
  </main>
  <script>window.__RULE_PROGRAM__ = __PROGRAM_JSON__;</script>
  <script>window.__RULE_PLAN__ = __RULE_PLAN_JSON__;</script>
  <script>window.__PLAY_MODEL__ = __PLAY_MODEL_JSON__;</script>
  <script>
__ENGINE_JS__
  </script>
  <script>
__MODEL_JS__
  </script>
  <script>
__APP_JS__
  </script>
</body>
</html>
"""
