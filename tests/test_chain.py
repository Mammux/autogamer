from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.learn.features import batch_features, feature_shapes
from autogamer.rules import BUILTINS, build_program
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import structural_program_errors
from tests.test_mechanics import _assert_js_matches, _js_state


def _chain_program(**kw):
    base = dict(
        width=4, height=4, win_type="line", k=3, directions=("h", "v"),
        mode="move", placement=None, movement="king", capture="replacement",
        initial="checker", max_turns=64, chain_capture=True,
    )
    base.update(kw)
    return build_program(**base)


def test_chain_capture_engine_js_and_features():
    prog = BUILTINS["chain_capture_4x4"]
    assert structural_program_errors(prog) == []
    assert "chain-capture" in program_summary(prog)
    c = compile_rules(prog)
    st0 = initial_state(c)
    # action 17 captures diagonally 0 -> 5? it leads to a forced continuation
    chain_first = None
    for a in sorted(legal_actions(c, st0)):
        s = step(c, st0, a)
        if s.chain_cell >= 0:
            chain_first = (a, s)
            break
    assert chain_first is not None
    a0, st1 = chain_first
    assert st1.turn == 0 and st1.chain_cell >= 0
    nxt = legal_actions(c, st1)
    assert nxt
    # every continuation must start from the chain cell and capture
    for a in nxt:
        q = a - c.n
        assert q // c.n == st1.chain_cell
        assert step(c, st1, a).p1.bit_count() < st1.p1.bit_count()
    seq = [a0]
    st_cur = st1
    while st_cur.result == -1 and st_cur.turn == 0 and st_cur.chain_cell >= 0 and len(seq) < 10:
        cont = legal_actions(c, st_cur)
        assert cont and all((a - c.n) // c.n == st_cur.chain_cell for a in cont)
        a1 = cont[0]
        seq.append(a1)
        st_cur = step(c, st_cur, a1)
    st2 = st_cur
    if st2.result == -1:
        assert st2.turn == 1 and st2.chain_cell == -1
    else:
        # a chain capture can finish the game by score before the turn passes
        assert st2.chain_cell == -1 and st2.result in (0, 1, 2)
    _assert_js_matches(c, _js_state(prog, [a0]), st1)
    _assert_js_matches(c, _js_state(prog, seq), st2)
    # chain flag adds one scalar feature (1 while a chain is active)
    assert feature_shapes(c)[1] == 3 + 17 + 1
    _, scalars = batch_features(c, [st0, st1, st2])
    assert scalars[0, -1] == 0.0 and scalars[1, -1] == 1.0 and scalars[2, -1] == 0.0


def test_chain_capture_optional_and_validation():
    base = _chain_program(chain_capture=False)
    assert structural_program_errors(base) == []
    c = compile_rules(base)
    st = initial_state(c)
    a = None
    for cand in sorted(legal_actions(c, st)):
        s = step(c, st, cand)
        if s.p1.bit_count() < st.p1.bit_count():
            a = cand
            break
    assert a is not None
    after = step(c, st, a)
    assert after.turn == 1 and after.chain_cell == -1

    # validation rejects incompatible combinations
    assert structural_program_errors(_chain_program(mode="place"))
    assert structural_program_errors(_chain_program(capture=None))
    assert structural_program_errors(_chain_program(action_points=2))
    pie_bad = _chain_program()
    pie_bad["setup"]["pie_rule"] = True
    assert structural_program_errors(pie_bad)
    assert structural_program_errors(_chain_program(phases=[{"advance": {"after_plies": 2}}, {}]))
    assert structural_program_errors(
        _chain_program(reserve={"initial": [1, 1], "capture_to_reserve": False})
    )
