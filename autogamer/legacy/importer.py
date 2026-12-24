"""One-way import of legacy Ruleset records into canonical rule programs."""

from __future__ import annotations

from typing import Any

from autogamer.rules.program import IR_SCHEMA, IR_SCHEMA_VERSION, canonical_program
from autogamer.rules.program_modules import sync_program_modules
from .schema import (
    PlayerRules,
    Ruleset,
    effective_player_rules,
    normalize,
    piece_def_to_dict,
)

def _spec_dict(spec: PlayerRules) -> dict[str, Any]:
    out = {
        "win_type": spec.win_type,
        "k": int(spec.k),
        "directions": list(spec.directions),
        "group_diagonal": bool(spec.group_diagonal),
        "misere": bool(spec.misere),
        "placement": spec.placement,
        "movement": spec.movement,
        "capture": spec.capture,
    }
    if spec.expr is not None:
        out["expr"] = canonical_expr(spec.expr)
    return out


def _objective_expr_for(rs: Ruleset, player: int, spec: PlayerRules) -> dict[str, Any] | None:
    wt = spec.win_type
    if wt == "line":
        return call("line", const(player), const(int(spec.k)), const(list(spec.directions)))
    if wt == "group":
        return call("group", const(player), const(int(spec.k)), const(bool(spec.group_diagonal)))
    if wt == "connect":
        src, tgt = ("top", "bottom") if player == 0 else ("left", "right")
        return call("connect", const(player), const(src), const(tgt))
    if wt == "expr":
        return canonical_expr(spec.expr) if spec.expr is not None else None
    if wt == "royal":
        return call("eq", call("royal_count", const(player)), const(1))
    return None


def program_from_ruleset(rs: Ruleset) -> dict[str, Any]:
    """One-way import/conversion from the legacy authoring schema to a program."""
    rs = normalize(rs)
    specs = (effective_player_rules(rs, 0), effective_player_rules(rs, 1))
    setup: dict[str, Any] = {
        "mode": rs.mode,
        "initial": rs.initial,
        "pie_rule": bool(rs.pie_rule),
        "max_turns": int(rs.max_turns),
        "repetition_limit": rs.repetition_limit,
        "pieces": [piece_def_to_dict(p) for p in rs.pieces],
        "initial_pieces": [[int(pl), int(cell), str(pid)] for pl, cell, pid in rs.initial_pieces],
        "komi": float(rs.komi),
        "ko_rule": rs.ko_rule,
        "allow_suicide": bool(rs.allow_suicide),
        "passes_to_end": int(rs.passes_to_end),
        "royal_check": bool(rs.royal_check),
    }
    base = {
        "schema": IR_SCHEMA,
        "version": IR_SCHEMA_VERSION,
        "board": {
            "width": int(rs.width),
            "height": int(rs.height),
            "blocked": [int(c) for c in rs.blocked],
        },
        "setup": setup,
        "players": [_spec_dict(s) for s in specs],
    }
    return canonical_program(sync_program_modules(base))


