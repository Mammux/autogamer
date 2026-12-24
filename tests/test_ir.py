import json

import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, Ruleset, normalize, ruleset_from_dict, ruleset_hash, ruleset_to_dict
from autogamer.rules.builtin import _KING, _ORTHO
from autogamer.rules.expr import (
    call,
    canonical_expr,
    compile_expr,
    const,
    expr_hash,
    validate_expr,
    validate_bytecode,
    var,
)
from autogamer.rules.program import (
    IR_SCHEMA_VERSION,
    ProgramRuntime,
    compile_program,
    program_from_ruleset,
    program_hash,
    validate_program,
)
from autogamer.rules.schema import MovePattern, PieceDef
from autogamer.rules.validate import structural_errors


def _or_line_connect_expr():
    return {
        "op": "or",
        "args": [
            call("line", var("player"), 3, ["h", "v", "d1", "d2"]),
            {
                "op": "if",
                "args": [
                    call("eq", var("player"), 0),
                    call("connect", var("player"), "top", "bottom"),
                    call("connect", var("player"), "left", "right"),
                ],
            },
        ],
    }


def test_expr_validation_canonicalization_and_bytecode():
    expr = call("and", call("eq", const(1), var("mover")), call("stone_count", var("player")))
    # expressions are just data; validate/canonicalize/hash/compile work on them
    assert validate_expr(expr) == []
    assert validate_expr({"op": "var", "name": "missing"})  # unbound variable rejected
    assert validate_expr({"op": "line", "args": [const(0)]})  # arity checked
    a = {"op": "and", "args": [call("line", var("player"), 3, ["v", "h"]), call("group", var("player"), 3, False)]}
    b = {"op": "and", "args": [call("group", var("player"), 3, False), call("line", var("player"), 3, ["h", "v"])]}
    assert canonical_expr(a) == canonical_expr(b)
    assert expr_hash(a) == expr_hash(b)
    code = compile_expr(a)
    assert validate_bytecode(code) == []
    assert validate_bytecode([["PUSH", 1], ["CALL", "line", 3]])  # stack underflow
    with pytest.raises(ValueError):
        compile_expr({"op": "unknown"})


def test_program_roundtrip_hash_and_compile_for_builtins():
    for name, rs in BUILTINS.items():
        prog = program_from_ruleset(rs)
        assert prog["schema"] == "autogamer.rule-ir"
        assert prog["version"] == IR_SCHEMA_VERSION
        assert validate_program(prog) == [], (name, validate_program(prog))
        compiled = compile_rules(prog)
        assert compiled.w == rs.width and compiled.h == rs.height
        plan = compile_program(prog)
        assert plan["program_hash"] == program_hash(prog)
        plan2 = compile_program(prog)
        assert plan == plan2  # deterministic bytecode compilation
        json.dumps(prog)

    # expression programs hash differently and validate their expressions
    rs = normalize(Ruleset(width=3, height=3, win_type="expr", expr=_or_line_connect_expr(), mode="place", max_turns=18))
    p1 = program_from_ruleset(rs)
    assert p1["objectives"]
    p2 = json.loads(json.dumps(p1))
    p2["objectives"][0]["when"] = call("line", var("player"), 3, ["h"])
    assert program_hash(p1) != program_hash(p2)
    bad = json.loads(json.dumps(p1))
    bad["objectives"][0]["when"] = {"op": "line", "args": [const(0)]}
    assert validate_program(bad)


def test_runtime_primitives():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    st = initial_state(c)
    st = step(c, st, 0)
    st = step(c, st, 4)
    st = step(c, st, 3)
    st = step(c, st, 5)
    st = step(c, st, 6)
    rt = ProgramRuntime(c, st, player=0)
    assert rt.eval_expr(call("line", const(0), const(3), const(["h", "v", "d1", "d2"])))
    assert not rt.eval_expr(call("line", const(1), const(3), const(["h", "v", "d1", "d2"])))
    assert rt.eval_expr(call("eq", call("stone_count", const(0)), const(3)))
    assert rt.eval_expr({"op": "any", "domain": "own_cells", "var": "c", "body": call("eq", call("cell_owner", var("c")), const(0))})
    assert rt.eval_expr(call("cell_is_edge", const(0), const("top")))
    assert rt.eval_expr({"op": "any", "domain": "cells", "var": "c", "body": call("group", const(0), const(1), const(False))})
    assert not rt.eval_expr(call("ring", const(0)))

    connect = compile_rules(BUILTINS["connect_5x5"])
    board = (1 << 0) | (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    rt2 = ProgramRuntime(connect, p0=board, p1=0, player=0)
    assert rt2.eval_expr(call("connect", const(0), const("top"), const("bottom")))
    assert not rt2.eval_expr(call("connect", const(0), const("left"), const("right")))
    ring_rs = normalize(Ruleset(width=5, height=5, win_type="group", k=3, mode="place", max_turns=50))
    ring_board = 0
    for cell in (1, 2, 3, 5, 8, 10, 13, 15, 16, 17):
        ring_board |= 1 << cell
    rt3 = ProgramRuntime(compile_rules(ring_rs), p0=ring_board, p1=0, player=0)
    assert rt3.eval_expr(call("ring", const(0)))


def test_expr_objective_engine_and_play_page():
    rs = normalize(Ruleset(width=3, height=3, win_type="expr", expr=_or_line_connect_expr(), mode="place", max_turns=18))
    assert structural_errors(rs) == []
    c = compile_rules(rs)
    st = initial_state(c)
    for a in (0, 1, 3, 2, 6):
        st = step(c, st, a)
    assert st.result == 0  # X top-bottom connection / vertical line
    assert rs.win_type == "expr"
    # serialized roundtrip keeps the expression
    assert ruleset_from_dict(ruleset_to_dict(rs)) == rs
    # canonicalization must not choke on dict expressions
    assert ruleset_hash(rs) == ruleset_hash(ruleset_from_dict(ruleset_to_dict(rs)))

    rec = {
        "ruleset_hash": ruleset_hash(rs),
        "ruleset": ruleset_to_dict(rs),
        "summary": str(rs),
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "custom objective" in text
    assert "window.__RULE_PLAN__" in text
    assert "window.__RULE_PROGRAM__" in text
    assert "__RULE_PLAN_JSON__" not in text
    assert "evalRuleCode" in text


def _check_pieces():
    return (
        PieceDef(id="K", moves=(MovePattern(steps=_KING),), royal=True),
        PieceDef(id="R", moves=(MovePattern(rays=_ORTHO),)),
    )


def test_piece_check_mode_legality_checkmate_and_stalemate():
    pieces = _check_pieces()
    # pinned rook: moving R from cell 1 to cell 5 exposes K on cell 0 to O rook on 3
    rs = normalize(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="royal",
            royal_check=True,
            pieces=pieces,
            initial_pieces=((0, 0, "K"), (0, 1, "R"), (1, 15, "K"), (1, 3, "R")),
            max_turns=60,
            repetition_limit=None,
        )
    )
    assert structural_errors(rs) == []
    assert ruleset_to_dict(rs)["royal_check"] is True
    c = compile_rules(rs)
    st = initial_state(c)
    acts = legal_actions(c, st)
    pinned = 16 + 1 * 16 + 5
    free = 16 + 1 * 16 + 2
    assert pinned not in acts
    assert free in acts
    # program contains the check legality condition and trigger
    prog = program_from_ruleset(rs)
    assert any(l["id"] == "royal_safety" for l in prog["legality"])
    assert any(t["id"] == "royal_safety" for t in prog["triggers"])
    assert any(t["id"] == "checkmate" for t in prog["triggers"])

    # checkmate position: X K at 0 is checked by O R at 1 protected by O K at 5
    mate = normalize(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="royal",
            royal_check=True,
            pieces=pieces,
            initial_pieces=((0, 0, "K"), (1, 1, "R"), (1, 5, "K")),
            max_turns=40,
            repetition_limit=None,
        )
    )
    cm = compile_rules(mate)
    stm = initial_state(cm)
    assert stm.result == 1
    assert legal_actions(cm, stm) == []

    # stalemate: X K at corner blocked by blocked cells, O K far away, X not in check
    stale = normalize(
        Ruleset(
            width=3,
            height=3,
            blocked=(1, 3),
            mode="pieces",
            win_type="royal",
            royal_check=True,
            pieces=pieces,
            initial_pieces=((0, 0, "K"), (1, 8, "K")),
            max_turns=40,
            repetition_limit=None,
        )
    )
    cs = compile_rules(stale)
    sts = initial_state(cs)
    assert sts.result == 2  # DRAW
    assert legal_actions(cs, sts) == []

    rec = {
        "ruleset_hash": ruleset_hash(rs),
        "ruleset": ruleset_to_dict(rs),
        "summary": str(rs),
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "Check:" in text
    assert "checkmate" in text.lower()
    assert "ruleRoyalAttacked" in text
    assert "royalCheck" in text


def test_check_mode_validation_rejects_bad_layouts():
    pieces = _check_pieces()
    # royal_check needs one royal per player
    bad = normalize(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="line",
            k=3,
            directions=("h",),
            royal_check=True,
            pieces=pieces,
            initial_pieces=((0, 0, "K"), (1, 15, "K")),
            max_turns=40,
            repetition_limit=None,
        )
    )
    assert not structural_errors(bad)  # one royal each is fine for line objective
    bad2 = normalize(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="royal",
            royal_check=True,
            pieces=(PieceDef(id="P", moves=(MovePattern(steps=_KING),)),),
            initial_pieces=((0, 0, "P"), (1, 15, "P")),
            max_turns=40,
            repetition_limit=None,
        )
    )
    assert any("royal" in e for e in structural_errors(bad2))
