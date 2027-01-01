import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import copy

import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.engine.game import State, ONGOING
from autogamer.eval.diagnostics import analyze_utilization, declared_mechanisms
from autogamer.play_page import PLAY_ENGINE_JS, render_play_page
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def
from autogamer.rules.complexity import program_complexity
from autogamer.rules.program import compile_program, program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_ops import _op_promotion, _op_win_type, random_program
from autogamer.rules.program_validate import structural_program_errors


def _promotion_program(promotes_to="R", promotion_cells=None):
    return build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def(
                "P",
                (move_pattern(steps=((0, -1),), capture="empty", relative=True),),
                promotes_to=promotes_to,
                promotion_cells=promotion_cells,
            ),
            piece_def(
                "R",
                (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),),
            ),
            piece_def(
                "Q",
                (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),),
            ),
        ),
        initial_pieces=((0, 13, "P"), (1, 0, "Q")),
        max_turns=40,
        repetition_limit=None,
    )


def _js_state(program, actions):
    jsc = shutil.which("jsc") or "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
    node = shutil.which("node")
    if Path(jsc).exists():
        runtime = [jsc]
        prefix = ""
    elif node:
        runtime = [node]
        prefix = "globalThis.print = console.log;\n"
    else:
        pytest.skip("no JavaScript runtime (jsc or node) available")
    plan = compile_program(program)
    script = (
        prefix
        + "globalThis.__RULE_PLAN__ = " + json.dumps(plan) + ";\n"
        + PLAY_ENGINE_JS
        + "\nvar program = " + json.dumps(program) + ";\n"
        + "var game = AutogamerPlay.createGame(program);\n"
        + "var state = AutogamerPlay.createState(game);\n"
        + "var seq = " + json.dumps(actions) + ";\n"
        + "for (var i = 0; i < seq.length; i++) state = AutogamerPlay.applyAction(game, state, seq[i]);\n"
        + "print(JSON.stringify({board: state.board, pieceType: state.pieceType, "
        + "result: state.result, legal: AutogamerPlay.legalActions(game, state), "
        + "actionsLeft: state.actionsLeft, phase: state.phase, phasePlies: state.phasePlies, "
        + "uses0: state.uses0, uses1: state.uses1, cooldown0: state.cooldown0, cooldown1: state.cooldown1, "
        + "reserve0: state.reserve0, reserve1: state.reserve1, chainCell: state.chainCell}));\n"
    )
    path = Path(tempfile.gettempdir()) / f"autogamer_mechanics_parity_{os.getpid()}.js"
    path.write_text(script, encoding="utf-8")
    try:
        out = subprocess.check_output(runtime + [str(path)], text=True)
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    return json.loads(out.strip().splitlines()[-1])


def _assert_js_matches(compiled, java_script_state, py_state):
    legal_py = legal_actions(compiled, py_state)
    assert sorted(int(x) for x in java_script_state["legal"]) == sorted(legal_py)
    expected_board = [
        1 if py_state.p0 & (1 << c) else (2 if py_state.p1 & (1 << c) else 0)
        for c in range(compiled.n)
    ]
    assert java_script_state["board"] == expected_board
    if compiled.piece_mode:
        id_to_idx = {pid: i for i, pid in enumerate(compiled.piece_ids)}
        for pl, attr in ((0, "pieces0"), (1, "pieces1")):
            for t, bb in enumerate(getattr(py_state, attr)):
                for c in range(compiled.n):
                    if bb & (1 << c):
                        assert java_script_state["pieceType"][c] == t
    py_res = py_state.result
    js_res = java_script_state["result"]
    if py_res == ONGOING:
        assert js_res is None
    elif py_res == 2:
        assert js_res == "draw"
    else:
        assert js_res == py_res
    if java_script_state.get("actionsLeft") is not None:
        assert int(java_script_state["actionsLeft"]) == int(getattr(py_state, "actions_left", 0))
    assert int(java_script_state.get("phase") or 0) == int(getattr(py_state, "phase", 0))
    assert int(java_script_state.get("phasePlies") or 0) == int(getattr(py_state, "phase_plies", 0))
    if getattr(compiled, "chain_capture", False):
        assert int(java_script_state.get("chainCell") if java_script_state.get("chainCell") is not None else -1) == int(
            getattr(py_state, "chain_cell", -1)
        )
    if getattr(compiled, "reserve_enabled", False):
        assert int(java_script_state.get("reserve0") or 0) == int(
            getattr(py_state, "reserve0", 0)
        )
        assert int(java_script_state.get("reserve1") or 0) == int(
            getattr(py_state, "reserve1", 0)
        )
    if compiled.has_piece_resources:
        for pl, key_u, key_c, res_attr in (
            (0, "uses0", "cooldown0", "resources0"),
            (1, "uses1", "cooldown1", "resources1"),
        ):
            us = list(java_script_state.get(key_u) or [])
            cs = list(java_script_state.get(key_c) or [])
            expected = {int(c): (int(u), int(cd)) for c, u, cd in getattr(py_state, res_attr)}
            for c in range(compiled.n):
                eu, ecd = expected.get(c, (-1, 0))
                assert int(us[c]) == eu, (pl, c, us[c], eu)
                assert int(cs[c]) == ecd, (pl, c, cs[c], ecd)


def test_goal_zone_modes_engine_summary_and_validation():
    for mode, cells, k, seq, expected in [
        ("all", [0, 1], 0, [0, 5, 1], 0),
        ("any", [0, 1], 0, [0], 0),
        ("at_least", [0, 1, 2], 2, [0, 5, 1], 0),
    ]:
        prog = build_program(
            width=4,
            height=4,
            win_type="goal",
            goal_cells=cells,
            goal_mode=mode,
            k=k,
            mode="place",
            max_turns=32,
        )
        assert structural_program_errors(prog) == []
        assert "goal[" in program_summary(prog)
        c = compile_rules(prog)
        st = initial_state(c)
        for a in seq:
            st = step(c, st, a)
        assert st.result == expected

    base = dict(width=4, height=4, win_type="goal", mode="place", max_turns=32)
    assert any("goal_cells" in e for e in structural_program_errors(build_program(**base, goal_cells=[])))
    assert any("out of range" in e for e in structural_program_errors(build_program(**base, goal_cells=[99])))
    deduped = build_program(**base, goal_cells=[0, 0])
    assert deduped["players"][0]["goal_cells"] == [0]
    assert structural_program_errors(deduped) == []
    assert any("goal_mode" in e for e in structural_program_errors(
        build_program(**base, goal_cells=[0], goal_mode="bogus")
    ))
    assert any("at_least" in e for e in structural_program_errors(
        build_program(**base, goal_cells=[0, 1], goal_mode="at_least", k=3)
    ))
    blocked = build_program(
        width=4, height=4, blocked=(0,), win_type="goal", goal_cells=[0], mode="place", max_turns=32
    )
    assert any("blocked" in e for e in structural_program_errors(blocked))
    # initial pieces on an already-complete goal are rejected
    bad_piece_goal = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="goal",
        goal_cells=[0],
        goal_mode="all",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),)),
        ),
        initial_pieces=((0, 0, "K"), (1, 15, "K")),
        max_turns=40,
        repetition_limit=None,
    )
    assert any("goal" in e for e in structural_program_errors(bad_piece_goal))


def test_promotion_engine_validation_and_diagnostics():
    prog = _promotion_program()
    assert structural_program_errors(prog) == []
    assert "promotions=P->R" in program_summary(prog)
    c = compile_rules(prog)
    seq = [
        16 + 13 * 16 + 9,
        16 + 0 * 16 + 4,
        16 + 9 * 16 + 5,
        16 + 4 * 16 + 8,
        16 + 5 * 16 + 1,
    ]
    st = initial_state(c)
    for a in seq:
        st = step(c, st, a)
    idx = {pid: i for i, pid in enumerate(c.piece_ids)}
    assert st.pieces0[idx["P"]] & (1 << 1) == 0
    assert st.pieces0[idx["R"]] & (1 << 1)
    assert "promotion" in program_complexity(prog)["features"]
    util = analyze_utilization(c, action_sequences=[seq], random_playouts=0, seed=0)
    assert "promotion" in declared_mechanisms(c)
    assert "piece_promotion" in util["triggers_fired"]
    assert util["exercised_counts"]["promotion"] > 0

    # Explicit promotion cells and validation errors
    explicit = _promotion_program(promotion_cells=([1], [14]))
    assert structural_program_errors(explicit) == []
    c_ex = compile_rules(explicit)
    r_idx = c_ex.piece_ids.index("R")
    st_ex = State(1 << 5, 1 << 15, 0, 0, (), ONGOING, (1 << 5, 0, 0), (0, 0, 1 << 15))
    st_after = step(c_ex, st_ex, 16 + 5 * 16 + 1)
    assert st_after.pieces0[r_idx] & (1 << 1)
    assert not (st_after.pieces0[0] & (1 << 1))

    bad = _promotion_program(promotes_to="Z")
    assert any("unknown piece" in e for e in structural_program_errors(bad))
    self_promote = build_program(
        width=4, height=4, mode="pieces", win_type="majority", placement=None, movement=None, capture=None,
        pieces=(piece_def("P", (move_pattern(steps=((0, -1),)),), promotes_to="P"),),
        initial_pieces=((0, 12, "P"), (1, 0, "P")), max_turns=40, repetition_limit=None,
    )
    assert any("itself" in e for e in structural_program_errors(self_promote))
    royal_target = build_program(
        width=4, height=4, mode="pieces", win_type="royal", placement=None, movement=None, capture=None,
        pieces=(
            piece_def("P", (move_pattern(steps=((0, -1),)),), promotes_to="K"),
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=True),
        ),
        initial_pieces=((0, 12, "P"), (1, 15, "K")), max_turns=40, repetition_limit=None,
    )
    assert any("royal" in e for e in structural_program_errors(royal_target))


def test_goal_and_promotion_play_page_and_js_parity():
    goal = build_program(
        width=4, height=4, win_type="goal", goal_cells=[0, 1], goal_mode="all",
        mode="place", max_turns=32,
    )
    rec = {
        "program_hash": program_hash(goal),
        "program": goal,
        "summary": program_summary(goal),
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "goal cells" in text
    assert "goal cell" in text
    assert "isObjectiveWinType" in text

    c_goal = compile_rules(goal)
    st_goal = initial_state(c_goal)
    for a in (0, 5, 1):
        st_goal = step(c_goal, st_goal, a)
    _assert_js_matches(c_goal, _js_state(goal, [0, 5, 1]), st_goal)

    promo = _promotion_program()
    rec2 = {
        "program_hash": program_hash(promo),
        "program": promo,
        "summary": program_summary(promo),
        "valid": True,
    }
    text2 = render_play_page(rec2, run_name="demo")
    assert "Promotion:" in text2
    assert "promotes to R" in text2
    assert "piecePromotesTo" in text2
    c_promo = compile_rules(promo)
    seq = [
        16 + 13 * 16 + 9,
        16 + 0 * 16 + 4,
        16 + 9 * 16 + 5,
        16 + 4 * 16 + 8,
        16 + 5 * 16 + 1,
    ]
    st_promo = initial_state(c_promo)
    for a in seq:
        st_promo = step(c_promo, st_promo, a)
    _assert_js_matches(c_promo, _js_state(promo, seq), st_promo)


def test_goal_and_promotion_mutations_and_diagnostics():
    rng = np.random.default_rng(7)
    ttt = BUILTINS["tic_tac_toe"]
    found_goal = None
    for _ in range(50):
        cand = _op_win_type(
            {
                "schema": "autogamer.rule-ir",
                "version": 2,
                "board": copy.deepcopy(ttt["board"]),
                "setup": copy.deepcopy(ttt["setup"]),
                "players": copy.deepcopy(ttt["players"]),
            },
            rng,
        )
        if cand is not None and cand["players"][0]["win_type"] == "goal":
            found_goal = cand
            break
    assert found_goal is not None
    assert structural_program_errors(found_goal) == []
    assert "goal_zone" in program_complexity(found_goal)["features"]

    found_promo = None
    chess = BUILTINS["simple_chess"]
    for _ in range(30):
        cand = _op_promotion(
            {
                "schema": "autogamer.rule-ir",
                "version": 2,
                "board": copy.deepcopy(chess["board"]),
                "setup": copy.deepcopy(chess["setup"]),
                "players": copy.deepcopy(chess["players"]),
            },
            rng,
        )
        if cand is not None:
            found_promo = cand
            break
    assert found_promo is not None
    assert structural_program_errors(found_promo) == []

    seen_goal = seen_promo = False
    for _ in range(120):
        prog = random_program(rng)
        if prog["players"][0].get("win_type") == "goal":
            seen_goal = True
        if any(p.get("promotes_to") for p in prog["setup"].get("pieces", [])):
            seen_promo = True
    assert seen_goal and seen_promo
