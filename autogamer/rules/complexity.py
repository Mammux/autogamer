"""Simple rule-complexity descriptor used to surface elegant rulesets."""

from __future__ import annotations

from typing import Any

from .expr import count_nodes


def program_complexity(program: dict[str, Any]) -> dict[str, Any]:
    """Complexity descriptor computed directly from a canonical rule program."""
    board = program.get("board") or {}
    setup = program.get("setup") or {}
    players = program.get("players") or []
    w = int(board.get("width", 3))
    h = int(board.get("height", 3))
    blocked = board.get("blocked") or []
    mode = str(setup.get("mode", "place"))
    win_type = str(players[0].get("win_type", "line")) if players else "line"
    features: list[str] = []
    score = 1
    topology = str(board.get("topology", "square") or "square")
    if topology != "square":
        score += 1
        features.append(f"topology:{topology}")
    if topology == "graph" and any(str(p.get("win_type", "")) == "line" for p in players):
        score += 1
        features.append("graph_line")
    if win_type == "territory":
        score += 1
        features.append("territory")
    regions = setup.get("regions") or []
    if regions:
        score += min(2, len(regions))
        features.append(f"regions:{len(regions)}")
    if int(setup.get("action_points", 1) or 1) > 1:
        score += 1
        features.append("action_points")
    if mode == "tempo":
        score += 1
        features.append("tempo")
    if setup.get("phases"):
        score += min(2, len(setup.get("phases") or []))
        features.append(f"phases:{len(setup.get('phases') or [])}")
    if isinstance(setup.get("reserve"), dict):
        score += 1
        features.append("reserve")
        if setup["reserve"].get("capture_to_reserve"):
            score += 1
            features.append("capture_to_reserve")
    if setup.get("chain_capture"):
        score += 1
        features.append("chain_capture")
    if blocked:
        score += 1
        features.append("blocked")
    if mode == "go":
        if float(setup.get("komi", 0.0) or 0.0) != 0.0:
            score += 1
            features.append("komi")
        if setup.get("ko_rule", "simple") != "simple":
            score += 1
            features.append("ko_rule")
        if setup.get("allow_suicide"):
            score += 1
            features.append("suicide")
        if int(setup.get("passes_to_end", 2)) != 2:
            score += 1
            features.append("passes")
        if win_type != "area":
            score += 1
            features.append(f"objective:{win_type}")
    elif mode == "pieces" or setup.get("pieces"):
        pieces = setup.get("pieces") or []
        if len(pieces) > 1:
            score += min(3, len(pieces) - 1)
            features.append(f"piece_types:{len(pieces)}")
        if any(bool(p.get("royal")) for p in pieces):
            score += 1
            features.append("royal")
        if win_type != "royal":
            score += 1
            features.append(f"objective:{win_type}")
        if len(setup.get("initial_pieces") or []) > 4:
            score += 1
            features.append("large_setup")
        if setup.get("royal_check"):
            score += 1
            features.append("royal_check")
        if any(piece.get("promotes_to") for piece in pieces):
            score += 1
            features.append("promotion")
        if any(
            str(pat.get("displacement", "none") or "none") != "none"
            for piece in pieces
            for pat in (piece.get("moves") or [])
        ):
            score += 1
            features.append("displacement")
        if any(piece.get("cooldown") for piece in pieces):
            score += 1
            features.append("cooldown")
        if any(piece.get("max_uses") for piece in pieces):
            score += 1
            features.append("limited_uses")
        if win_type == "goal":
            score += 1
            features.append("goal_zone")
        if win_type == "expr" and players and players[0].get("expr") is not None:
            score += min(3, 1 + count_nodes(players[0]["expr"]) // 4)
            features.append(f"objective_expr:{count_nodes(players[0]['expr'])}")
    else:
        s0 = players[0] if players else {}
        s1 = players[1] if len(players) > 1 else s0
        if s0 != s1:
            score += 2
            features.append("asymmetric")
        if mode in ("both", "place_then_move"):
            score += 1
            features.append(f"mode:{mode}")
        if any(s.get("placement") not in (None, "any") for s in (s0, s1)):
            score += 1
            features.append("restricted_placement")
        if s0.get("movement") is not None:
            score += 1
            features.append("movement")
        if any(s.get("capture") for s in (s0, s1)):
            score += 1
            features.append("capture")
        if setup.get("pie_rule"):
            score += 1
            features.append("pie")
        if setup.get("initial", "none") != "none":
            score += 1
            features.append("initial_setup")
        if win_type == "connect":
            score += 1
            features.append("connect")
        if win_type == "goal":
            score += 1
            features.append("goal_zone")
        if win_type == "expr" and s0.get("expr") is not None:
            score += min(3, 1 + count_nodes(s0["expr"]) // 4)
            features.append(f"objective_expr:{count_nodes(s0['expr'])}")
        if win_type == "group":
            score += 1
            features.append(f"group>={s0.get('k', 3)}")
        if any(s.get("misere") for s in (s0, s1)):
            score += 1
            features.append("misere")
    label = "simple" if score <= 2 else ("medium" if score <= 4 else "complex")
    return {"score": score, "label": label, "features": features}


def rule_complexity(program: dict[str, Any]) -> dict[str, Any]:
    """Public alias for program complexity."""
    return program_complexity(program)
