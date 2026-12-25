import copy

import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.engine.game import ONGOING, position_key
from autogamer.eval.diagnostics import analyze_utilization, behavior_profile
from autogamer.learn.features import batch_features, feature_shapes
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def
from autogamer.rules.complexity import program_complexity
from autogamer.rules.program import program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_ops import (
    _op_action_points,
    _op_displacement,
    _op_phases,
    _op_piece_resources,
    _op_regions,
    _op_win_type,
    random_program,
)
from autogamer.rules.program_validate import structural_program_errors
from tests.test_mechanics import _assert_js_matches, _js_state


def _rec(prog, summary=None):
    return {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": summary or program_summary(prog),
        "valid": True,
    }


def test_territory_region_scoring_validation_and_js_parity():
    prog = build_program(
        width=3,
        height=3,
        win_type="territory",
        regions=[[0, 1], [3, 4]],
        mode="place",
        max_turns=9,
    )
    assert structural_program_errors(prog) == []
    assert "territory" in program_summary(prog)
    assert "territory" in program_complexity(prog)["features"]
    c = compile_rules(prog)
    st = initial_state(c)
    seq = [0, 3, 1, 4, 2, 6, 5, 7, 8]
    for a in seq:
        st = step(c, st, a)
    assert st.result == 0
    _assert_js_matches(c, _js_state(prog, seq), st)

    # invalid regions
    overlap = build_program(
        width=3, height=3, win_type="territory", regions=[[0, 1], [1, 2]], mode="place", max_turns=9
    )
    assert any("overlap" in e for e in structural_program_errors(overlap))
    missing = build_program(width=3, height=3, win_type="territory", mode="place", max_turns=9)
    assert any("regions" in e for e in structural_program_errors(missing))
    blocked = build_program(
        width=3, height=3, blocked=(0,), win_type="territory", regions=[[0, 1]], mode="place", max_turns=9
    )
    assert any("blocked" in e for e in structural_program_errors(blocked))
    text = render_play_page(_rec(prog), run_name="demo")
    assert "region cell" in text
    assert "region" in text.lower()

    rng = np.random.default_rng(3)
    base = {
        "schema": "autogamer.rule-ir",
        "version": 2,
        "board": copy.deepcopy(BUILTINS["tic_tac_toe"]["board"]),
        "setup": copy.deepcopy(BUILTINS["tic_tac_toe"]["setup"]),
        "players": copy.deepcopy(BUILTINS["tic_tac_toe"]["players"]),
    }
    found = None
    for _ in range(80):
        cand = _op_win_type(base, rng)
        if cand is not None and cand["players"][0]["win_type"] == "territory":
            found = cand
            break
    assert found is not None and found["setup"].get("regions")
    changed = _op_regions({"schema": "autogamer.rule-ir", "version": 2, "board": found["board"], "setup": found["setup"], "players": found["players"]}, rng)
    assert changed is not None and structural_program_errors(changed) == []
    assert "regions" in " ".join(program_complexity(changed)["features"])


def test_push_swap_displacement_validation_js_parity_and_play_page():
    swap = build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def("A", (move_pattern(rays=((1, 0),), capture="capture", displacement="swap"),)),
            piece_def("B", (move_pattern(rays=((-1, 0),), capture="capture", displacement="swap"),)),
        ),
        initial_pieces=((0, 0, "A"), (1, 1, "B")),
        max_turns=36,
        repetition_limit=None,
    )
    assert structural_program_errors(swap) == []
    c = compile_rules(swap)
    st = initial_state(c)
    action = 9 + 0 * 9 + 1
    st2 = step(c, st, action)
    assert int(st2.pieces0[0]) & (1 << 1)
    assert int(st2.pieces1[1]) & (1 << 0)
    _assert_js_matches(c, _js_state(swap, [action]), st2)
    text = render_play_page(_rec(swap), run_name="demo")
    assert "swap" in text.lower()

    push = build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def("A", (move_pattern(rays=((1, 0),), capture="capture", displacement="push"),)),
            piece_def("B", (move_pattern(steps=((1, 0), (-1, 0)),),)),
        ),
        initial_pieces=((0, 0, "A"), (1, 1, "B")),
        max_turns=36,
        repetition_limit=None,
    )
    assert structural_program_errors(push) == []
    cp = compile_rules(push)
    stp = step(cp, initial_state(cp), action)
    assert int(stp.pieces0[0]) & (1 << 1)
    assert int(stp.pieces1[1]) & (1 << 2)
    _assert_js_matches(cp, _js_state(push, [action]), stp)
    assert "push" in render_play_page(_rec(push), run_name="demo").lower()

    blocked_push = build_program(
        width=3,
        height=3,
        blocked=(2,),
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def("A", (move_pattern(rays=((1, 0),), capture="capture", displacement="push"),)),
            piece_def("B", (move_pattern(steps=((1, 0),),),)),
        ),
        initial_pieces=((0, 0, "A"), (1, 1, "B")),
        max_turns=36,
        repetition_limit=None,
    )
    cb = compile_rules(blocked_push)
    assert action not in legal_actions(cb, initial_state(cb))
    bad_disp = build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(piece_def("A", (move_pattern(rays=((1, 0),), capture="empty", displacement="push"),)),),
        initial_pieces=((0, 0, "A"), (1, 8, "A")),
        max_turns=36,
        repetition_limit=None,
    )
    assert any("displacement" in e for e in structural_program_errors(bad_disp))
    rng = np.random.default_rng(4)
    disp = _op_displacement(
        {
            "schema": "autogamer.rule-ir",
            "version": 2,
            "board": swap["board"],
            "setup": swap["setup"],
            "players": swap["players"],
        },
        rng,
    )
    assert disp is not None


def test_action_points_engine_validation_features_js_and_mutation():
    prog = build_program(
        width=3, height=3, win_type="line", k=3, mode="place", action_points=2, max_turns=18
    )
    assert structural_program_errors(prog) == []
    assert "actions=2" in program_summary(prog)
    assert "action_points" in program_complexity(prog)["features"]
    c = compile_rules(prog)
    st = initial_state(c)
    assert st.actions_left == 2 and st.turn == 0
    act = 0
    st1 = step(c, st, act)
    assert st1.turn == 0 and st1.actions_left == 1 and st1.result == ONGOING
    assert c.swap_action in legal_actions(c, st1)
    st2 = step(c, st1, c.swap_action)
    assert st2.turn == 1 and st2.actions_left == 2
    assert position_key(c, st1.p0, st1.p1, 0, 1) != position_key(c, st1.p0, st1.p1, 0, 2)
    _assert_js_matches(c, _js_state(prog, [act, c.swap_action]), st2)
    x, s = batch_features(c, [st])
    assert feature_shapes(c)[1] == s.shape[1]
    assert s.shape[1] == 3 + 17 + 1
    assert s[0, -1] == pytest.approx(1.0)

    bad_pie = build_program(
        width=3,
        height=3,
        win_type="line",
        k=3,
        mode="place",
        pie_rule=True,
        action_points=2,
        max_turns=18,
    )
    assert any("pie" in e for e in structural_program_errors(bad_pie))
    bad_go = build_program(
        width=5, height=5, mode="go", action_points=2, max_turns=100, repetition_limit=None
    )
    assert any("action_points" in e for e in structural_program_errors(bad_go))
    mut = _op_action_points(
        {
            "schema": "autogamer.rule-ir",
            "version": 2,
            "board": copy.deepcopy(BUILTINS["tic_tac_toe"]["board"]),
            "setup": copy.deepcopy(BUILTINS["tic_tac_toe"]["setup"]),
            "players": copy.deepcopy(BUILTINS["tic_tac_toe"]["players"]),
        },
        np.random.default_rng(2),
    )
    assert mut is not None and structural_program_errors(mut) == []


def test_cooldowns_and_limited_uses_engine_features_js_and_mutation():
    king = (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),)
    prog = build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def("A", king, cooldown=1),
            piece_def("B", king, max_uses=1),
        ),
        initial_pieces=((0, 0, "A"), (0, 1, "B"), (1, 8, "A"), (1, 7, "B")),
        max_turns=36,
        repetition_limit=None,
    )
    assert structural_program_errors(prog) == []
    assert "resources=" in program_summary(prog)
    feats = program_complexity(prog)["features"]
    assert "cooldown" in feats and "limited_uses" in feats
    c = compile_rules(prog)
    assert c.has_piece_resources
    st = initial_state(c)
    assert feature_shapes(c)[0][0] == c.feature_channels == 2 * 2 + 3 + 4
    x, s = batch_features(c, [st])
    assert x.shape == (1, c.feature_channels, 3, 3)
    # P0 A: 0->3 (move down), P1 A: 8->5 (move up)
    a0 = 9 + 0 * 9 + 3
    a1 = 9 + 8 * 9 + 5
    st1 = step(c, st, a0)
    _assert_js_matches(c, _js_state(prog, [a0]), st1)
    st2 = step(c, st1, a1)
    # Next P0 turn: A at 3 rests, B at 1 can move (but B can use its one use once).
    legal0 = legal_actions(c, st2)
    assert not any((9 <= a < 9 + 81) and (a - 9) // 9 == 3 for a in legal0)
    assert any((9 <= a < 9 + 81) and (a - 9) // 9 == 1 for a in legal0)
    # Move B 1->0; then advance P1 and P0 turns to see A still resting then movable.
    b_move = 9 + 1 * 9 + 0
    st3 = step(c, st2, b_move)
    # B uses are now 0 (max_uses=1)
    assert dict((cell, (us, cd)) for cell, us, cd in st3.resources0)[0][0] == 0
    st4 = step(c, st3, 9 + 7 * 9 + 6)
    # A has rested one turn; after P1 move + P0 turn start, cooldown reaches 0.
    legal4 = legal_actions(c, st4)
    assert any((9 <= a < 9 + 81) and (a - 9) // 9 == 3 for a in legal4)
    assert not any((9 <= a < 9 + 81) and (a - 9) // 9 == 0 for a in legal4)  # B exhausted
    _assert_js_matches(c, _js_state(prog, [a0, a1, b_move, 9 + 7 * 9 + 6]), st4)

    bad = build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(piece_def("A", king, cooldown=0),),
        initial_pieces=((0, 0, "A"), (1, 8, "A")),
        max_turns=36,
        repetition_limit=None,
    )
    # cooldown=0 is omitted by builder -> valid default; malformed manual field should fail
    bad_manual = dict(bad)
    bad_manual["setup"] = dict(bad["setup"])
    bad_manual["setup"]["pieces"] = [dict(bad["setup"]["pieces"][0], cooldown=0)]
    assert any("cooldown" in e for e in structural_program_errors(bad_manual))

    rng = np.random.default_rng(9)
    mut = _op_piece_resources(
        {
            "schema": "autogamer.rule-ir",
            "version": 2,
            "board": prog["board"],
            "setup": prog["setup"],
            "players": prog["players"],
        },
        rng,
    )
    assert mut is not None and structural_program_errors(mut) == []
    seen_resources = False
    for _ in range(120):
        q = random_program(rng)
        if any(p.get("cooldown") or p.get("max_uses") for p in q["setup"].get("pieces", [])):
            seen_resources = True
            break
    assert seen_resources


def test_phased_objectives_engine_validation_js_and_mutation():
    phases = [{"advance": {"after_plies": 2}}, {}]
    obj0 = {
        "win_type": "line",
        "k": 3,
        "directions": ["h", "v", "d1", "d2"],
        "group_diagonal": False,
        "misere": False,
        "expr": None,
    }
    obj1 = {
        "win_type": "goal",
        "k": 0,
        "directions": [],
        "group_diagonal": False,
        "misere": False,
        "expr": None,
        "goal_cells": [4],
        "goal_mode": "any",
    }
    prog = build_program(
        width=3,
        height=3,
        mode="place",
        max_turns=18,
        phases=phases,
        phase_objectives=[obj0, obj1],
    )
    assert structural_program_errors(prog) == []
    assert "phases=2" in program_summary(prog)
    assert "phases:2" in program_complexity(prog)["features"]
    c = compile_rules(prog)
    assert c.phase_count == 2
    st = initial_state(c)
    assert st.phase == 0 and st.phase_plies == 0
    st1 = step(c, st, 0)
    assert st1.phase == 0 and st1.phase_plies == 1
    # Phase 1 goal is not active yet even if someone occupies cell 4.
    st2 = step(c, st1, 4)
    assert st2.phase == 1 and st2.phase_plies == 0
    assert st2.result == 1  # P1 owns cell 4 when phase 1 goal becomes active
    _assert_js_matches(c, _js_state(prog, [0, 4]), st2)
    x, s = batch_features(c, [st])
    assert s.shape[1] == 3 + 17 + 2
    assert s[0, -2] == pytest.approx(0.0)

    no_objs = build_program(width=3, height=3, mode="place", max_turns=18, phases=phases)
    assert any("phase_objectives" in e for e in structural_program_errors(no_objs))
    bad_last = build_program(
        width=3,
        height=3,
        mode="place",
        max_turns=18,
        phases=[{"advance": {"after_plies": 2}}, {"advance": {"on_capture": True}}],
        phase_objectives=[obj0, obj0],
    )
    assert any("last phase" in e for e in structural_program_errors(bad_last))
    rng = np.random.default_rng(5)
    base = {
        "schema": "autogamer.rule-ir",
        "version": 2,
        "board": copy.deepcopy(BUILTINS["tic_tac_toe"]["board"]),
        "setup": copy.deepcopy(BUILTINS["tic_tac_toe"]["setup"]),
        "players": copy.deepcopy(BUILTINS["tic_tac_toe"]["players"]),
    }
    mut = None
    for _ in range(20):
        mut = _op_phases(base, rng)
        if mut is not None and mut["setup"].get("phases"):
            break
    assert mut is not None and mut["setup"].get("phases")
    assert structural_program_errors(mut) == []
    text = render_play_page(_rec(prog), run_name="demo")
    assert "Phases:" in text
