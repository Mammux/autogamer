import numpy as np

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.eval.diagnostics import analyze_utilization
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, build_program
from autogamer.rules.complexity import rule_complexity
from autogamer.rules.geometry import connection_path, has_connection
from autogamer.rules.program import canonical_program, program_hash, program_json
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_ops import _base_of, _op_misere, _op_win_type
from autogamer.rules.program_validate import (
    structural_program_errors,
    validate_program_playable,
)


def test_geometry_connection_orthogonal_only():
    board = (1 << 0) | (1 << 3) | (1 << 6)
    assert has_connection(board, 3, 3, 0)
    assert connection_path(board, 3, 3, 0) == board
    assert not has_connection(board, 3, 3, 1)
    diag = (1 << 0) | (1 << 4) | (1 << 8)
    assert not has_connection(diag, 3, 3, 0)
    row = (1 << 3) | (1 << 4) | (1 << 5)
    assert has_connection(row, 3, 3, 1)
    assert not has_connection(row, 3, 3, 0)


def test_connect_engine_x_and_o_wins():
    prog = build_program(width=3, height=3, win_type="connect", mode="place", max_turns=18)
    c = compile_rules(prog)
    st = initial_state(c)
    for a in (0, 1, 3, 2, 6):
        st = step(c, st, a)
    assert st.result == 0

    st = initial_state(c)
    for a in (0, 3, 1, 4, 8, 5):
        st = step(c, st, a)
    assert st.result == 1

    st = initial_state(c)
    for a in (0, 1, 4, 2, 8):
        st = step(c, st, a)
    assert st.result == -1


def test_connect_builtin_validates_and_diagnoses():
    prog = BUILTINS["connect_5x5"]
    assert prog["players"][0]["win_type"] == "connect"
    assert structural_program_errors(prog) == []
    ok, errs, stats = validate_program_playable(prog, playouts=8, seed=0)
    assert ok and not errs
    assert stats["mean_length"] > 2
    usage = analyze_utilization(compile_rules(prog), random_playouts=6, seed=0)
    assert usage["dead"] == []
    assert "placement" in usage["declared"]

    # builders normalize fields that do not apply to connect objectives
    base = build_program(width=5, height=5, win_type="connect", mode="place", max_turns=50)
    noisy = build_program(
        width=5,
        height=5,
        win_type="connect",
        k=5,
        directions=("h",),
        group_diagonal=True,
        misere=True,
        mode="place",
        max_turns=50,
    )
    assert program_hash(base) == program_hash(noisy)


def test_connect_mutation_can_switch_to_and_from_connect():
    rng = np.random.default_rng(0)
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    seen_connect = False
    for _ in range(80):
        cand = _op_win_type(_base_of(ttt), rng)
        assert cand is not None and not structural_program_errors(cand)
        if cand["players"][0]["win_type"] == "connect":
            seen_connect = True
    assert seen_connect

    connect = canonical_program(BUILTINS["connect_5x5"])
    for _ in range(20):
        cand = _op_misere(_base_of(connect), rng)
        assert cand is not None and not structural_program_errors(cand)
        assert cand["players"][0]["win_type"] in ("line", "group", "majority", "connect", "expr", "goal", "territory")


def test_complexity_descriptor():
    assert rule_complexity(BUILTINS["tic_tac_toe"])["label"] == "simple"
    assert rule_complexity(BUILTINS["connect_5x5"])["score"] >= 2
    assert rule_complexity(BUILTINS["simple_chess"])["label"] == "complex"
    assert "piece_types" in " ".join(rule_complexity(BUILTINS["simple_chess"])["features"])


def test_connect_play_page_text_and_js_engine():
    prog = BUILTINS["connect_5x5"]
    rec = {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": program_summary(prog),
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "connect your stones from one edge to the opposite edge" in text
    assert "connecting your two edges wins immediately" in text
    assert "connectionPath" in text
    assert 'spec.win_type === "connect"' in text
