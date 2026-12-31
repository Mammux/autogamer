import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.learn.features import batch_features, feature_shapes
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, build_program
from autogamer.rules.program import program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import structural_program_errors
from tests.test_mechanics import _assert_js_matches, _js_state


def _record(prog):
    return {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": program_summary(prog),
        "valid": True,
    }


def test_tempo_turn_structure_engine_and_js_parity():
    prog = BUILTINS["tempo_4x4"]
    assert structural_program_errors(prog) == []
    assert "mode=tempo" in program_summary(prog)
    c = compile_rules(prog)
    st0 = initial_state(c)
    assert st0.tempo_stage == 0
    legal0 = legal_actions(c, st0)
    assert len(legal0) == 16  # placement step first
    a0 = 5
    st1 = step(c, st0, a0)
    assert st1.turn == 0 and st1.tempo_stage == 1 and st1.ply == 1
    legal1 = legal_actions(c, st1)
    assert legal1 and all(a >= c.n for a in legal1)  # movement step only
    a1 = legal1[0]
    st2 = step(c, st1, a1)
    assert st2.turn == 1 and st2.tempo_stage == 0 and st2.ply == 2
    seq = [a0, a1]
    # play one opponent step, then a second step if the game is still ongoing
    for _ in range(2):
        if st2.result != -1:
            break
        a = int(legal_actions(c, st2)[0])
        seq.append(a)
        st2 = step(c, st2, a)
    py = initial_state(c)
    for a in seq:
        py = step(c, py, a)
    _assert_js_matches(c, _js_state(prog, seq), py)
    # features include the tempo-stage scalar (0 then 1 after placement)
    assert feature_shapes(c)[1] == 3 + 17 + 1
    _, s0 = batch_features(c, [st0])
    _, s1 = batch_features(c, [st1])
    assert s0[0, -1] == 0.0 and s1[0, -1] == 1.0


def test_tempo_placement_win_and_validation():
    prog = build_program(
        width=3, height=3, win_type="line", k=3, mode="tempo",
        placement="any", movement="step", max_turns=32,
    )
    assert structural_program_errors(prog) == []
    c = compile_rules(prog)
    st = initial_state(c)
    for a in (0, 4, 1, 5, 2):
        st = step(c, st, a)
    # X completes the top line on its placement step; no movement needed
    assert st.result == 0
    _assert_js_matches(c, _js_state(prog, [0, 4, 1, 5, 2]), st)

    assert structural_program_errors(
        build_program(width=4, height=4, mode="tempo", placement="any",
                      movement=None, max_turns=32)
    )
    assert structural_program_errors(
        build_program(width=4, height=4, mode="tempo", placement="any",
                      movement="step", pie_rule=True, max_turns=32)
    )
    assert structural_program_errors(
        build_program(width=4, height=4, mode="tempo", placement="any",
                      movement="step", action_points=2, max_turns=32)
    )


def test_tempo_play_page_bullets_and_builtins():
    text = render_play_page(_record(BUILTINS["tempo_4x4"]), run_name="demo")
    assert "Turn tempo" in text
    assert "placement step" in text and "movement step" in text
    for name in ("tempo_4x4", "hex_lines_4x4", "hex_connect_5x5", "graph_connect_3x3"):
        assert structural_program_errors(BUILTINS[name]) == []
    assert BUILTINS["graph_connect_3x3"]["board"]["topology"] == "graph"
