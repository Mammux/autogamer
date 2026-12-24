"""Simple rule-complexity descriptor used to surface elegant rulesets."""

from __future__ import annotations

from typing import Any

from .expr import count_nodes
from .schema import Ruleset, effective_player_rules, normalize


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


def rule_complexity(rs: Ruleset) -> dict[str, Any]:
    """Return a coarse complexity score/label and the contributing features."""
    rs = normalize(rs)
    features: list[str] = []
    score = 1  # base placement game
    if rs.blocked:
        score += 1
        features.append("blocked")
    if rs.mode == "go":
        if rs.komi != 0.0:
            score += 1
            features.append("komi")
        if rs.ko_rule != "simple":
            score += 1
            features.append("ko_rule")
        if rs.allow_suicide:
            score += 1
            features.append("suicide")
        if rs.passes_to_end != 2:
            score += 1
            features.append("passes")
        if rs.win_type not in ("area",):
            score += 1
            features.append(f"objective:{rs.win_type}")
    elif rs.mode == "pieces" or rs.pieces:
        if len(rs.pieces) > 1:
            extra = min(3, len(rs.pieces) - 1)
            score += extra
            features.append(f"piece_types:{len(rs.pieces)}")
        if any(p.royal for p in rs.pieces):
            score += 1
            features.append("royal")
        if rs.win_type not in ("royal",):
            score += 1
            features.append(f"objective:{rs.win_type}")
        if len(rs.initial_pieces) > 4:
            score += 1
            features.append("large_setup")
        if rs.royal_check:
            score += 1
            features.append("royal_check")
        if rs.win_type == "expr" and rs.expr is not None:
            score += min(3, 1 + count_nodes(rs.expr) // 4)
            features.append(f"objective_expr:{count_nodes(rs.expr)}")
    else:
        s0 = effective_player_rules(rs, 0)
        s1 = effective_player_rules(rs, 1)
        if s0 != s1:
            score += 2
            features.append("asymmetric")
        spec = s0
        if rs.mode in ("both", "place_then_move"):
            score += 1
            features.append(f"mode:{rs.mode}")
        if any(s.placement not in (None, "any") for s in (s0, s1)):
            score += 1
            features.append("restricted_placement")
        if spec.movement is not None:
            score += 1
            features.append("movement")
        if any(s.capture for s in (s0, s1)):
            score += 1
            features.append("capture")
        if rs.pie_rule:
            score += 1
            features.append("pie")
        if rs.initial != "none":
            score += 1
            features.append("initial_setup")
        if rs.win_type == "connect":
            score += 1
            features.append("connect")
        if rs.win_type == "expr" and spec.expr is not None:
            score += min(3, 1 + count_nodes(spec.expr) // 4)
            features.append(f"objective_expr:{count_nodes(spec.expr)}")
        if rs.win_type == "group":
            score += 1
            features.append(f"group>={rs.k}")
        if any(s.misere for s in (s0, s1)):
            score += 1
            features.append("misere")
    if score <= 2:
        label = "simple"
    elif score <= 4:
        label = "medium"
    else:
        label = "complex"
    return {"score": score, "label": label, "features": features}
