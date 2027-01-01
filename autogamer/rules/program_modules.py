"""Derived module construction for rule programs.

Base program fields (board, setup, player abilities) are expanded into the
executable modules (actions, triggers, objectives, legality, scoring,
termination).  Program-native mutations edit either the base fields and call
``sync_program_modules`` or edit synchronized module parameters directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .expr import call, const, not_, var


@dataclass(frozen=True, slots=True)
class ProgramPlayer:
    win_type: str = "line"
    k: int = 3
    directions: tuple[str, ...] = ("h", "v", "d1", "d2")
    group_diagonal: bool = False
    misere: bool = False
    placement: str | None = "any"
    movement: str | None = None
    capture: str | None = None
    expr: dict[str, Any] | None = None
    goal_cells: tuple[int, ...] = ()
    goal_mode: str = "all"
    connect_from: tuple[int, ...] | None = None
    connect_to: tuple[int, ...] | None = None


def program_players(program: dict[str, Any]) -> tuple[ProgramPlayer, ProgramPlayer]:
    players = program.get("players") or []
    out: list[ProgramPlayer] = []
    for spec in players[:2]:
        out.append(
            ProgramPlayer(
                win_type=str(spec.get("win_type", "line")),
                k=int(spec.get("k", 3)),
                directions=tuple(str(d) for d in spec.get("directions", ("h", "v", "d1", "d2"))),
                group_diagonal=bool(spec.get("group_diagonal", False)),
                misere=bool(spec.get("misere", False)),
                placement=spec.get("placement", "any"),
                movement=spec.get("movement"),
                capture=spec.get("capture"),
                expr=spec.get("expr"),
                goal_cells=tuple(int(c) for c in (spec.get("goal_cells") or ())),
                goal_mode=str(spec.get("goal_mode", "all")),
                connect_from=(
                    tuple(int(c) for c in spec["connect_from"])
                    if spec.get("connect_from") is not None
                    else None
                ),
                connect_to=(
                    tuple(int(c) for c in spec["connect_to"])
                    if spec.get("connect_to") is not None
                    else None
                ),
            )
        )
    while len(out) < 2:
        out.append(out[0] if out else ProgramPlayer())
    return out[0], out[1]


def _objective_expr_for(player: int, spec: dict[str, Any]) -> dict[str, Any] | None:
    wt = spec.get("win_type")
    if wt == "line":
        return call("line", const(player), const(int(spec.get("k", 3))), const(list(spec.get("directions", []))))
    if wt == "group":
        return call(
            "group",
            const(player),
            const(int(spec.get("k", 3))),
            const(bool(spec.get("group_diagonal", False))),
        )
    if wt == "connect":
        src, tgt = ("top", "bottom") if player == 0 else ("left", "right")
        return call("connect", const(player), const(src), const(tgt))
    if wt == "expr":
        expr = spec.get("expr")
        return expr
    if wt == "goal":
        cells = sorted(int(c) for c in (spec.get("goal_cells") or []))
        mode = str(spec.get("goal_mode", "all"))
        k = int(spec.get("k", 0)) if mode == "at_least" else 0
        return call("goal_cells", const(player), const(cells), const(mode), const(k))
    if wt == "royal":
        return call("eq", call("royal_count", const(player)), const(1))
    return None


def _default_termination(setup: dict[str, Any], players: list[dict[str, Any]]) -> dict[str, Any]:
    mode = setup.get("mode", "place")
    rep = "draw" if setup.get("repetition_limit") is not None else "none"
    win_type = players[0].get("win_type", "line") if players else "line"
    if mode == "go":
        return {
            "ply_limit": "score",
            "passes_end": "score",
            "no_actions": "score",
            "full_board": "none",
            "repetition": "none",
        }
    if mode == "pieces":
        if win_type in ("majority", "territory"):
            return {
                "ply_limit": "score",
                "no_actions": "score",
                "full_board": "score",
                "repetition": "none",
            }
        return {
            "ply_limit": "draw",
            "no_actions": "mover_wins",
            "full_board": "none",
            "repetition": "none",
        }
    if win_type in ("majority", "territory"):
        return {
            "ply_limit": "score",
            "no_actions": "score",
            "full_board": "score",
            "repetition": "score" if setup.get("repetition_limit") is not None else "none",
        }
    return {
        "ply_limit": "draw",
        "no_actions": "full_draw_else_mover_wins",
        "full_board": "none",
        "repetition": rep,
    }


def program_summary(program: dict[str, Any]) -> str:
    """Human-readable one-line summary generated from program fields."""
    from .expr import describe_expr

    p = program
    board = p.get("board") or {}
    setup = p.get("setup") or {}
    players = p.get("players") or []
    w, h = int(board.get("width", 3)), int(board.get("height", 3))
    mode = str(setup.get("mode", "place"))
    blocked = board.get("blocked") or []
    s0 = players[0] if players else {}
    s1 = players[1] if len(players) > 1 else s0
    win_type = str(s0.get("win_type", "line"))
    misere = bool(s0.get("misere", False))

    def obj_label(spec: dict[str, Any]) -> str:
        wt = spec.get("win_type")
        if wt == "line":
            text = f"line k={spec.get('k', 3)}[{'/'.join(spec.get('directions') or ())}]"
        elif wt == "group":
            text = f"group>={spec.get('k', 3)}{'(8)' if spec.get('group_diagonal') else '(4)'}"
        elif wt == "connect":
            text = "connect edges"
        elif wt == "expr":
            text = f"expr[{describe_expr(spec.get('expr')) if spec.get('expr') else 'missing'}]"
        elif wt == "goal":
            cells = spec.get("goal_cells") or []
            mode = spec.get("goal_mode", "all")
            detail = mode if mode != "at_least" else f"at_least>{spec.get('k', 1)}"
            text = f"goal[{detail}:{cells}]"
        elif wt == "territory":
            text = f"territory[{len(setup.get('regions') or [])} regions]"
        else:
            text = "majority"
        if spec.get("misere"):
            text += " misere"
        return text

    if mode == "go":
        obj_bits = "" if win_type == "area" else f" objective={win_type}"
        if bool(s0.get("misere", False)):
            obj_bits += " misere"
        topo_bit = (
            f" topology={str(board.get('topology', 'square'))}"
            if str(board.get("topology", "square")) != "square"
            else ""
        )
        return (
            f"{w}x{h}{topo_bit} area-score-Go komi={float(setup.get('komi', 0.0)):g} ko={setup.get('ko_rule', 'simple')} "
            f"suicide={'allowed' if setup.get('allow_suicide') else 'forbidden'} "
            f"passes={setup.get('passes_to_end', 2)}{obj_bits} max_turns={setup.get('max_turns', 2 * w * h)}"
        )
    if mode == "pieces":
        pieces = setup.get("pieces") or []
        ids = ",".join(str(piece.get("id", "")) for piece in pieces)
        royals = sum(1 for piece in pieces if piece.get("royal"))
        obj = "royal-capture" if win_type == "royal" else f"{win_type}-goal"
        check = " check" if setup.get("royal_check") else ""
        promos = [
            f"{piece.get('id')}->{piece.get('promotes_to')}"
            for piece in pieces
            if piece.get("promotes_to")
        ]
        promo_text = f" promotions={'/'.join(promos)}" if promos else ""
        res_bits = []
        for piece in pieces:
            parts = []
            if piece.get("cooldown"):
                parts.append(f"cd={piece.get('cooldown')}")
            if piece.get("max_uses"):
                parts.append(f"uses={piece.get('max_uses')}")
            if parts:
                res_bits.append(f"{piece.get('id')}({','.join(parts)})")
        res_text = f" resources=[{'/'.join(res_bits)}]" if res_bits else ""
        if isinstance(setup.get("reserve"), dict):
            rinit = (setup["reserve"] or {}).get("initial") or [0, 0]
            rbits = [f"reserve={int(rinit[0])}/{int(rinit[1])}"]
            if setup["reserve"].get("capture_to_reserve"):
                rbits.append("capture->reserve")
            res_text += " " + " ".join(rbits)
        ap = int(setup.get("action_points", 1) or 1)
        ap_text = f" actions={ap}" if ap > 1 else ""
        topo_bit = (
            f" topology={str(board.get('topology', 'square'))}"
            if str(board.get("topology", "square")) != "square"
            else ""
        )
        return (
            f"{w}x{h}{topo_bit} {obj} pieces=[{ids}] royals={royals} "
            f"start={len(setup.get('initial_pieces') or [])} mode=pieces{check}{promo_text}{res_text}{ap_text} max_turns={setup.get('max_turns', 2 * w * h)}"
        )
    bits = [f"{w}x{h}"]
    topology = str(board.get("topology", "square") or "square")
    if topology != "square":
        bits.append(f"topology={topology}")
        if topology == "graph":
            bits.append(f"edges={len(board.get('edges') or [])}")
    if blocked:
        bits.append(f"{len(blocked)} blocked")
    if win_type == "line":
        if topology == "graph":
            bits.append(f"{s0.get('k', 3)}-path")
        else:
            bits.append(f"{s0.get('k', 3)}-in-row[{'/'.join(s0.get('directions') or ())}]")
    elif win_type == "group":
        bits.append(f"group>={s0.get('k', 3)}{'(8)' if s0.get('group_diagonal') else '(4)'}")
    elif win_type == "connect":
        custom = any(
            spec.get("connect_from") is not None or spec.get("connect_to") is not None
            for spec in (s0, s1)
        )
        bits.append("connect(custom terminals)" if custom else "connect(X top-bottom, O left-right)")
    elif win_type == "expr":
        bits.append(f"expr-goal[{describe_expr(s0.get('expr')) if s0.get('expr') else 'missing'}]")
    elif win_type == "goal":
        cells = s0.get("goal_cells") or []
        gmode = s0.get("goal_mode", "all")
        detail = gmode if gmode != "at_least" else f"at_least>{s0.get('k', 1)}"
        bits.append(f"goal[{detail}:{cells}]")
    elif win_type == "territory":
        bits.append(f"territory[{len(setup.get('regions') or [])} regions]")
    else:
        bits.append("majority")
    if misere:
        bits.append("misere")
    bits.append(f"mode={mode}")
    ap = int(setup.get("action_points", 1) or 1)
    if ap > 1:
        bits.append(f"actions={ap}")
    if s0.get("placement"):
        bits.append(f"place={s0.get('placement')}")
    if s0.get("movement"):
        bits.append(f"move={s0.get('movement')}")
    if s0.get("capture"):
        bits.append(f"capture={s0.get('capture')}")
    if str(setup.get("initial", "none")) != "none":
        bits.append(f"initial={setup.get('initial')}")
    if setup.get("pie_rule"):
        bits.append("pie")
    bits.append(f"max_turns={setup.get('max_turns', 2 * w * h)}")
    if setup.get("phases"):
        bits.append(f"phases={len(setup.get('phases') or [])}")
    if isinstance(setup.get("reserve"), dict):
        rinit = (setup["reserve"] or {}).get("initial") or [0, 0]
        bits.append(f"reserve={int(rinit[0])}/{int(rinit[1])}")
        if setup["reserve"].get("capture_to_reserve"):
            bits.append("capture->reserve")
    if setup.get("chain_capture"):
        bits.append("chain-capture")
    if s0 != s1:
        diffs = []
        if obj_label(s0) != obj_label(s1):
            diffs.append(f"goal X={obj_label(s0)} O={obj_label(s1)}")
        for field in ("placement", "movement", "capture"):
            if s0.get(field) != s1.get(field):
                diffs.append(f"{field} X={s0.get(field) or 'none'} O={s1.get(field) or 'none'}")
        bits.append("asym: " + "; ".join(diffs))
    return " ".join(bits)


def sync_program_modules(program: dict[str, Any]) -> dict[str, Any]:
    """Populate actions/triggers/objectives/legality/scoring/termination."""
    p = dict(program)
    setup = dict(p.get("setup") or {})
    players = [dict(x) for x in (p.get("players") or [])]
    pieces = list(setup.get("pieces") or [])
    mode = str(setup.get("mode", "place"))
    win_type = str(players[0].get("win_type", "line")) if players else "line"

    triggers: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    legality: list[dict[str, Any]] = []
    objectives: list[dict[str, Any]] = []
    scoring: list[dict[str, Any]] = []

    if mode == "go":
        actions.append({"kind": "place", "target": "empty"})
        actions.append({"kind": "pass"})
        triggers.append(
            {
                "id": "go_capture",
                "event": "after_place",
                "when": const(True),
                "effects": [{"effect": "remove_zero_liberty_opponent_groups"}],
            }
        )
        triggers.append(
            {
                "id": "go_suicide",
                "event": "after_place",
                "when": const(True),
                "effects": [
                    {
                        "effect": "remove_own_zero_liberty_group",
                        "allowed": bool(setup.get("allow_suicide", False)),
                    }
                ],
            }
        )
        triggers.append(
            {
                "id": "go_ko",
                "event": "before_place",
                "when": const(True),
                "effects": [
                    {"effect": "forbid_repeated_position", "rule": str(setup.get("ko_rule", "simple"))}
                ],
            }
        )
        triggers.append(
            {
                "id": "go_pass",
                "event": "on_action",
                "when": const(True),
                "effects": [
                    {
                        "effect": "increment_pass_counter",
                        "passes_to_end": int(setup.get("passes_to_end", 2)),
                    }
                ],
            }
        )
    elif mode == "pieces":
        actions.append({"kind": "move", "source": "own_piece", "target": "move_pattern"})
        if isinstance(setup.get("reserve"), dict):
            actions.append({"kind": "drop"})
        triggers.append(
            {
                "id": "piece_capture",
                "event": "after_move",
                "when": const(True),
                "effects": [{"effect": "remove_destination_opponent_piece"}],
            }
        )
        if any(piece.get("promotes_to") for piece in pieces):
            triggers.append(
                {
                    "id": "piece_promotion",
                    "event": "after_move",
                    "when": const(True),
                    "effects": [{"effect": "promote_moved_piece"}],
                }
            )
        if any(bool(piece.get("royal")) for piece in pieces):
            triggers.append(
                {
                    "id": "piece_royal_capture",
                    "event": "after_move",
                    "when": const(True),
                    "effects": [{"effect": "royal_capture_wins"}],
                }
            )
        if bool(setup.get("royal_check", False)):
            triggers.append(
                {
                    "id": "royal_safety",
                    "event": "before_action",
                    "when": not_(call("royal_attacked", var("player"))),
                    "effects": [{"effect": "forbid_action"}],
                }
            )
            triggers.append(
                {
                    "id": "checkmate",
                    "event": "after_action",
                    "when": call(
                        "and",
                        call("royal_attacked", var("opponent")),
                        not_(call("has_legal_move", var("opponent"))),
                    ),
                    "effects": [{"effect": "declare_mover_win"}],
                }
            )
            legality.append(
                {
                    "id": "royal_safety",
                    "applies_to": "mover",
                    "when": not_(call("royal_attacked", var("player"))),
                }
            )
    else:
        if mode in ("place", "both", "place_then_move", "tempo"):
            if any(spec.get("placement") is not None for spec in players):
                actions.append(
                    {
                        "kind": "place",
                        "placement": sorted(
                            {str(spec.get("placement")) for spec in players if spec.get("placement") is not None}
                        ),
                    }
                )
        if mode in ("move", "both", "place_then_move", "tempo"):
            if any(spec.get("movement") is not None for spec in players):
                actions.append(
                    {
                        "kind": "move",
                        "movement": sorted(
                            {str(spec.get("movement")) for spec in players if spec.get("movement") is not None}
                        ),
                    }
                )
        if isinstance(setup.get("reserve"), dict):
            actions.append({"kind": "drop"})
        if bool(setup.get("pie_rule", False)):
            actions.append({"kind": "swap", "condition": "pie_rule"})
            triggers.append(
                {
                    "id": "pie_swap",
                    "event": "on_turn_start",
                    "when": const(True),
                    "effects": [{"effect": "swap_sides"}],
                }
            )
        captures: dict[str, list[int]] = {}
        for pl, spec in enumerate(players):
            cap = spec.get("capture")
            if cap:
                captures.setdefault(str(cap), []).append(pl)
        for kind, pls in sorted(captures.items()):
            effect_name = {
                "replacement": "replace_destination_piece",
                "custodian": "remove_bracketed_run",
                "flip": "flip_bracketed_run",
            }.get(kind, f"capture_{kind}")
            triggers.append(
                {
                    "id": f"capture_{kind}",
                    "event": "after_action",
                    "players": pls,
                    "when": const(True),
                    "effects": [{"effect": effect_name}],
                }
            )
        if mode == "place_then_move":
            triggers.append(
                {
                    "id": "phase_placement_then_movement",
                    "event": "on_turn_start",
                    "when": const(True),
                    "effects": [{"effect": "unlock_movement_when_no_placement"}],
                }
            )

    phases = list(setup.get("phases") or [])
    has_phases = bool(phases) and any(spec.get("phase_objectives") for spec in players)
    if phases:
        for pi, pdef in enumerate(phases):
            adv = (pdef or {}).get("advance") if isinstance(pdef, dict) else None
            if not isinstance(adv, dict) or not adv:
                continue
            eff: dict[str, Any] = {
                "effect": "advance_phase",
                "from": pi,
                "to": pi + 1,
            }
            if adv.get("after_plies") is not None:
                eff["after_plies"] = int(adv["after_plies"])
            if adv.get("on_capture"):
                eff["on_capture"] = True
            when_expr = adv.get("when")
            triggers.append(
                {
                    "id": f"phase_advance_{pi}",
                    "event": "after_action",
                    "when": when_expr if isinstance(when_expr, dict) else const(True),
                    "effects": [eff],
                }
            )
    for pl, spec in enumerate(players):
        wt = spec.get("win_type")
        expr = _objective_expr_for(pl, spec)
        if has_phases:
            phase_objs = spec.get("phase_objectives") or []
            for pi, pspec in enumerate(phase_objs):
                if not isinstance(pspec, dict):
                    continue
                pwt = str(pspec.get("win_type", wt))
                pexpr = _objective_expr_for(pl, pspec)
                if pwt == "royal":
                    objectives.append(
                        {
                            "id": f"phase_{pi}_royal_{pl}",
                            "player": pl,
                            "phase": pi,
                            "when": call("eq", call("royal_count", const(1 - pl)), const(0)),
                            "outcome": "win",
                        }
                    )
                elif pwt in ("line", "group", "connect", "goal", "expr") and pexpr is not None:
                    objectives.append(
                        {
                            "id": f"phase_{pi}_{pwt}_{pl}",
                            "player": pl,
                            "phase": pi,
                            "when": pexpr,
                            "outcome": "win",
                        }
                    )
        elif wt == "expr":
            if expr is not None:
                objectives.append(
                    {"id": f"constructor_{pl}", "player": pl, "when": expr, "outcome": "win"}
                )
        elif wt in ("line", "group", "connect"):
            if expr is not None:
                objectives.append(
                    {"id": f"pattern_{pl}", "player": pl, "when": expr, "outcome": "win"}
                )
        elif wt == "goal":
            if expr is not None:
                objectives.append(
                    {"id": f"goal_{pl}", "player": pl, "when": expr, "outcome": "win"}
                )
        elif wt == "royal":
            objectives.append(
                {
                    "id": f"royal_capture_{pl}",
                    "player": pl,
                    "when": call("eq", call("royal_count", const(1 - pl)), const(0)),
                    "outcome": "win",
                }
            )
    if mode == "pieces" and any(bool(piece.get("royal")) for piece in pieces):
        for pl, spec in enumerate(players):
            if spec.get("win_type") != "royal":
                objectives.append(
                    {
                        "id": f"royal_capture_{pl}",
                        "player": pl,
                        "when": call("eq", call("royal_count", const(1 - pl)), const(0)),
                        "outcome": "win",
                    }
                )

    if win_type in ("majority", "territory") or mode == "go":
        for pl in (0, 1):
            if win_type == "territory":
                n_cells = int((p.get("board") or {}).get("width", 3)) * int(
                    (p.get("board") or {}).get("height", 3)
                )
                value = call(
                    "add",
                    call("mul", call("region_score", const(pl)), const(n_cells + 1)),
                    call("stone_count", const(pl)),
                )
            elif mode == "go":
                if win_type == "majority":
                    value = call("stone_count", const(pl))
                else:
                    value = call("area_score", const(pl))
                komi = float(setup.get("komi", 0.0) or 0.0)
                if pl == 1 and komi:
                    value = {"op": "add", "args": [value, const(komi)]}
            else:
                value = call("stone_count", const(pl))
            scoring.append({"id": f"score_{pl}", "player": pl, "value": value})

    p["actions"] = actions
    p["triggers"] = triggers
    p["objectives"] = objectives
    p["legality"] = legality
    p["scoring"] = scoring
    p["termination"] = _default_termination(setup, players)
    p["setup"] = setup
    p["players"] = players
    return p
