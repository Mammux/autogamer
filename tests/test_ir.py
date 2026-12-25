import json

import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def
from autogamer.rules.builders import KING, ORTHO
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
    canonical_program,
    compile_program,
    program_hash,
    validate_program,
)
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import structural_program_errors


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
    assert validate_expr(expr) == []
    assert validate_expr({"op": "var", "name": "missing"})
    assert validate_expr({"op": "line", "args": [const(0)]})
    a = {"op": "and", "args": [call("line", var("player"), 3, ["v", "h"]), call("group", var("player"), 3, False)]}
    b = {"op": "and", "args": [call("group", var("player"), 3, False), call("line", var("player"), 3, ["h", "v"])]}
    assert canonical_expr(a) == canonical_expr(b)
    assert expr_hash(a) == expr_hash(b)
    code = compile_expr(a)
    assert validate_bytecode(code) == []
    assert validate_bytecode([["PUSH", 1], ["CALL", "line", 3]])
    with pytest.raises(ValueError):
        compile_expr({"op": "unknown"})


def test_program_hash_and_compile_for_builtins():
    for name, prog in BUILTINS.items():
        assert prog["schema"] == "autogamer.rule-ir"
        assert prog["version"] == IR_SCHEMA_VERSION
        assert validate_program(prog) == [], (name, validate_program(prog))
        assert structural_program_errors(prog) == [], name
        assert canonical_program(prog) == prog
        compiled = compile_rules(prog)
        assert compiled.w == prog["board"]["width"] and compiled.h == prog["board"]["height"]
        plan = compile_program(prog)
        assert plan["program_hash"] == program_hash(prog)
        assert plan == compile_program(prog)
        assert "mechanics" in plan and "termination" in plan
        json.dumps(prog)

    p1 = build_program(
        width=3,
        height=3,
        win_type="expr",
        expr=_or_line_connect_expr(),
        mode="place",
        max_turns=18,
    )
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
    for a in (0, 4, 3, 5, 6):
        st = step(c, st, a)
    rt = ProgramRuntime(c, st, player=0)
    assert rt.eval_expr(call("line", const(0), const(3), const(["h", "v", "d1", "d2"])))
    assert not rt.eval_expr(call("line", const(1), const(3), const(["h", "v", "d1", "d2"])))
    assert rt.eval_expr(call("eq", call("stone_count", const(0)), const(3)))
    assert rt.eval_expr(
        {
            "op": "any",
            "domain": "own_cells",
            "var": "c",
            "body": call("eq", call("cell_owner", var("c")), const(0)),
        }
    )
    assert rt.eval_expr(call("cell_is_edge", const(0), const("top")))
    assert not rt.eval_expr(call("ring", const(0)))

    connect = compile_rules(BUILTINS["connect_5x5"])
    board = (1 << 0) | (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    rt2 = ProgramRuntime(connect, p0=board, p1=0, player=0)
    assert rt2.eval_expr(call("connect", const(0), const("top"), const("bottom")))
    assert not rt2.eval_expr(call("connect", const(0), const("left"), const("right")))
    ring_prog = build_program(width=5, height=5, win_type="group", k=3, mode="place", max_turns=50)
    ring_board = 0
    for cell in (1, 2, 3, 5, 8, 10, 13, 15, 16, 17):
        ring_board |= 1 << cell
    rt3 = ProgramRuntime(compile_rules(ring_prog), p0=ring_board, p1=0, player=0)
    assert rt3.eval_expr(call("ring", const(0)))


def test_expr_objective_engine_and_play_page():
    prog = build_program(
        width=3,
        height=3,
        win_type="expr",
        expr=_or_line_connect_expr(),
        mode="place",
        max_turns=18,
    )
    assert structural_program_errors(prog) == []
    c = compile_rules(prog)
    st = initial_state(c)
    for a in (0, 1, 3, 2, 6):
        st = step(c, st, a)
    assert st.result == 0
    assert prog["players"][0]["win_type"] == "expr"
    assert canonical_program(prog) == prog
    rec = {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": program_summary(prog),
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
        piece_def("K", (move_pattern(steps=KING),), royal=True),
        piece_def("R", (move_pattern(rays=ORTHO),)),
    )


def test_piece_check_mode_legality_checkmate_and_stalemate():
    pieces = _check_pieces()
    prog = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        royal_check=True,
        pieces=pieces,
        initial_pieces=((0, 0, "K"), (0, 1, "R"), (1, 15, "K"), (1, 3, "R")),
        max_turns=60,
        repetition_limit=None,
    )
    assert structural_program_errors(prog) == []
    assert prog["setup"]["royal_check"] is True
    c = compile_rules(prog)
    st = initial_state(c)
    acts = legal_actions(c, st)
    pinned = 16 + 1 * 16 + 5
    free = 16 + 1 * 16 + 2
    assert pinned not in acts
    assert free in acts
    assert any(l["id"] == "royal_safety" for l in prog["legality"])
    assert any(t["id"] == "royal_safety" for t in prog["triggers"])
    assert any(t["id"] == "checkmate" for t in prog["triggers"])

    mate = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        royal_check=True,
        pieces=pieces,
        initial_pieces=((0, 0, "K"), (1, 1, "R"), (1, 5, "K")),
        max_turns=40,
        repetition_limit=None,
    )
    cm = compile_rules(mate)
    stm = initial_state(cm)
    assert stm.result == 1
    assert legal_actions(cm, stm) == []

    stale = build_program(
        width=3,
        height=3,
        blocked=(1, 3),
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        royal_check=True,
        pieces=pieces,
        initial_pieces=((0, 0, "K"), (1, 8, "K")),
        max_turns=40,
        repetition_limit=None,
    )
    cs = compile_rules(stale)
    sts = initial_state(cs)
    assert sts.result == 2
    assert legal_actions(cs, sts) == []

    rec = {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": program_summary(prog),
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "Check:" in text
    assert "checkmate" in text.lower()
    assert "ruleRoyalAttacked" in text
    assert "royalCheck" in text


def test_check_mode_validation_rejects_bad_layouts():
    pieces = _check_pieces()
    bad = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="line",
        k=3,
        directions=("h",),
        placement=None,
        movement=None,
        capture=None,
        royal_check=True,
        pieces=pieces,
        initial_pieces=((0, 0, "K"), (1, 15, "K")),
        max_turns=40,
        repetition_limit=None,
    )
    assert structural_program_errors(bad) == []
    bad2 = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        royal_check=True,
        pieces=(piece_def("P", (move_pattern(steps=KING),)),),
        initial_pieces=((0, 0, "P"), (1, 15, "P")),
        max_turns=40,
        repetition_limit=None,
    )
    assert any("royal" in e for e in structural_program_errors(bad2))
