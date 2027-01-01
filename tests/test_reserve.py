import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.learn.features import batch_features, feature_shapes
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import structural_program_errors
from tests.test_mechanics import _assert_js_matches, _js_state


def _classic_reserve():
    return build_program(
        width=4,
        height=4,
        win_type="majority",
        mode="both",
        placement=None,
        movement="any",
        capture="replacement",
        initial="corners",
        max_turns=32,
        reserve={"initial": [1, 1], "capture_to_reserve": True},
    )


def _piece_reserve():
    return build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(piece_def("P", (move_pattern(steps=((1, 0),)),)),),
        initial_pieces=((0, 0, "P"), (1, 8, "P")),
        max_turns=30,
        repetition_limit=None,
        reserve={"initial": [1, 1], "capture_to_reserve": True, "piece": "P"},
    )


def test_classic_reserve_drop_capture_and_js_parity():
    prog = _classic_reserve()
    assert structural_program_errors(prog) == []
    assert "reserve=1/1" in program_summary(prog)
    c = compile_rules(prog)
    st = initial_state(c)
    assert (st.reserve0, st.reserve1) == (1, 1)
    acts = legal_actions(c, st)
    assert 1 in acts  # drop action uses the placement action id space
    assert c.n + 0 * c.n + c.n - 1 in acts  # capture move 0 -> 15
    # drop a reserve stone and pass the turn
    st_drop = step(c, st, 4)
    assert st_drop.p0 & (1 << 4)
    assert st_drop.reserve0 == 0 and st_drop.reserve1 == 1
    # capture with replacement sends the captured stone to the mover's reserve
    cap_action = c.n + 0 * c.n + (c.n - 1)
    st_cap = step(c, st, cap_action)
    assert st_cap.p0 & (1 << (c.n - 1)) and st_cap.p1 == 0
    assert st_cap.reserve0 == 2 and st_cap.reserve1 == 1
    seq = [4, 14, cap_action]
    st_seq = st
    for a in seq:
        # use only legal actions in this short sequence
        if a not in legal_actions(c, st_seq):
            break
        st_seq = step(c, st_seq, a)
    _assert_js_matches(c, _js_state(prog, seq[:1]), st_drop)
    _assert_js_matches(c, _js_state(prog, [cap_action]), st_cap)
    # reserve adds two trailing scalar features
    assert feature_shapes(c)[1] == 3 + 17 + 2
    _, scalars = batch_features(c, [st, st_drop])
    assert scalars[0, -2:].tolist() == [0.25, 0.25]
    assert scalars[1, -2:].tolist() == [0.25, 0.0]


def test_piece_reserve_drop_capture_and_js_parity():
    prog = _piece_reserve()
    assert structural_program_errors(prog) == []
    c = compile_rules(prog)
    st = initial_state(c)
    assert (st.reserve0, st.reserve1) == (1, 1)
    acts = legal_actions(c, st)
    assert 4 in acts  # empty-cell drop action < N
    assert c.n + 0 * c.n + 1 in acts  # normal move pattern 0 -> 1
    st_drop = step(c, st, 4)
    t_idx = c.piece_ids.index("P")
    assert st_drop.pieces0[t_idx] & (1 << 4)
    assert st_drop.reserve0 == 0 and st_drop.reserve1 == 1
    _assert_js_matches(c, _js_state(prog, [4]), st_drop)
    # capture: P at 0 moves to 8 (not in its pattern), so test capture with a
    # custom adjacent piece pattern
    cap_prog = build_program(
        width=3, height=3, mode="pieces", win_type="majority",
        placement=None, movement=None, capture=None,
        pieces=(piece_def("P", (move_pattern(steps=((1, 1), (1, -1), (1, 0)), capture="any"),)),),
        initial_pieces=((0, 0, "P"), (1, 4, "P")),
        max_turns=30, repetition_limit=None,
        reserve={"initial": [0, 0], "capture_to_reserve": True, "piece": "P"},
    )
    assert structural_program_errors(cap_prog) == []
    cc = compile_rules(cap_prog)
    cst = initial_state(cc)
    cap_a = cc.n + 0 * cc.n + 4
    assert cap_a in legal_actions(cc, cst)
    cst2 = step(cc, cst, cap_a)
    assert cst2.reserve0 == 1
    _assert_js_matches(cc, _js_state(cap_prog, [cap_a]), cst2)


def test_reserve_validation_and_builtin():
    assert structural_program_errors(
        build_program(
            width=3, height=3, mode="go", win_type="area", max_turns=40,
            reserve={"initial": [1, 1], "capture_to_reserve": False},
        )
    )
    assert structural_program_errors(
        build_program(
            width=3, height=3, mode="pieces", win_type="majority",
            placement=None, movement=None, capture=None,
            pieces=(piece_def("P", (move_pattern(steps=((1, 0),)),)),),
            initial_pieces=((0, 0, "P"), (1, 8, "P")), max_turns=30,
            repetition_limit=None,
            reserve={"initial": [1, 1], "capture_to_reserve": False, "piece": "Z"},
        )
    )
    assert structural_program_errors(
        build_program(
            width=4, height=4, win_type="line", k=3, mode="both",
            placement="any", movement="step", max_turns=32,
            reserve={"initial": [1, 1], "capture_to_reserve": False},
        )
    )
    builtin = BUILTINS["drop_duel_4x4"]
    assert structural_program_errors(builtin) == []
    assert "reserve=2/2" in program_summary(builtin)
    c = compile_rules(builtin)
    st = initial_state(c)
    assert (st.reserve0, st.reserve1) == (2, 2)
    acts = legal_actions(c, st)
    assert 1 in acts and c.n + 0 * c.n + 1 in acts
