import numpy as np

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.eval.diagnostics import analyze_utilization
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, Ruleset, normalize, ruleset_from_dict, ruleset_hash, ruleset_to_dict
from autogamer.rules.complexity import rule_complexity
from autogamer.rules.geometry import connection_path, has_connection
from autogamer.rules.validate import structural_errors, validate_ruleset


def test_geometry_connection_orthogonal_only():
    # 3x3: X on left column connects top-bottom; diagonal-only stones do not.
    board = (1 << 0) | (1 << 3) | (1 << 6)
    assert has_connection(board, 3, 3, 0)
    assert connection_path(board, 3, 3, 0) == board
    assert not has_connection(board, 3, 3, 1)
    diag = (1 << 0) | (1 << 4) | (1 << 8)
    assert not has_connection(diag, 3, 3, 0)
    # O connects left-right along the middle row
    row = (1 << 3) | (1 << 4) | (1 << 5)
    assert has_connection(row, 3, 3, 1)
    assert not has_connection(row, 3, 3, 0)


def test_connect_engine_x_and_o_wins():
    rs = normalize(Ruleset(width=3, height=3, win_type="connect", mode="place", max_turns=18))
    c = compile_rules(rs)
    st = initial_state(c)
    # X: 0,3,6 links top to bottom; O plays elsewhere
    for a in (0, 1, 3, 2, 6):
        st = step(c, st, a)
    assert st.result == 0

    st = initial_state(c)
    # O: 3,4,5 links left to right; X does not connect
    for a in (0, 3, 1, 4, 8, 5):
        st = step(c, st, a)
    assert st.result == 1

    # diagonal X stones do not trigger a connection
    st = initial_state(c)
    for a in (0, 1, 4, 2, 8):
        st = step(c, st, a)
    assert st.result == -1


def test_connect_builtin_validates_and_diagnoses():
    rs = BUILTINS["connect_5x5"]
    assert rs.win_type == "connect"
    assert structural_errors(rs) == []
    ok, errs, stats = validate_ruleset(rs, playouts=8, seed=0)
    assert ok and not errs
    assert stats["mean_length"] > 2
    usage = analyze_utilization(compile_rules(rs), random_playouts=6, seed=0)
    assert usage["dead"] == []
    assert "placement" in usage["declared"]

    # normalization clears fields that do not apply to connect objectives
    d = ruleset_to_dict(rs)
    d.update({"k": 5, "directions": ["h"], "group_diagonal": True, "misere": True})
    rs2 = ruleset_from_dict(d)
    assert rs2.k == 0 and rs2.directions == () and not rs2.group_diagonal and not rs2.misere
    assert ruleset_hash(rs2) == ruleset_hash(rs)


def test_connect_mutation_can_switch_to_and_from_connect():
    from autogamer.rules.mutate import _op_classic_win_type, _op_misere

    rng = np.random.default_rng(0)
    ttt = BUILTINS["tic_tac_toe"]
    seen_connect = False
    for _ in range(60):
        cand = _op_classic_win_type(ttt, rng)
        assert not structural_errors(cand)
        if cand.win_type == "connect":
            seen_connect = True
    assert seen_connect

    # misere toggle on a connect ruleset changes objective instead of adding misere
    connect = BUILTINS["connect_5x5"]
    for _ in range(20):
        cand = _op_misere(connect, rng)
        assert not structural_errors(cand)
        assert cand.win_type in ("line", "group", "majority", "connect", "expr")


def test_complexity_descriptor():
    assert rule_complexity(BUILTINS["tic_tac_toe"])["label"] == "simple"
    assert rule_complexity(BUILTINS["connect_5x5"])["score"] >= 2
    assert rule_complexity(BUILTINS["simple_chess"])["label"] == "complex"
    assert "piece_types" in " ".join(rule_complexity(BUILTINS["simple_chess"])["features"])


def test_connect_play_page_text_and_js_engine():
    rs = BUILTINS["connect_5x5"]
    rec = {
        "ruleset_hash": ruleset_hash(rs),
        "ruleset": ruleset_to_dict(rs),
        "summary": str(rs),
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "connect your stones from one edge to the opposite edge" in text
    assert "connecting your two edges wins immediately" in text
    assert "connectionPath" in text
    assert 'spec.win_type === "connect"' in text
