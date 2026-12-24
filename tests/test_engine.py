import numpy as np

from autogamer.engine import (
    action_space_size,
    compile_rules,
    decode_action,
    initial_state,
    legal_actions,
    step,
)
from autogamer.engine.game import DRAW, ONGOING
from autogamer.rules import BUILTINS
from autogamer.rules.program_ops import random_program
from tests.program_helpers import (
    make_program,
    move_pattern,
    normalize,
    piece_def,
    player_spec,
    validate_ruleset,
    with_player_rules,
)


def play_sequence(rs, actions):
    c = compile_rules(rs)
    st = initial_state(c)
    for a in actions:
        assert a in legal_actions(c, st), f"illegal action {a} in {decode_action(c, a)}"
        st = step(c, st, a)
    return c, st


def test_tic_tac_toe_game_tree_counts():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    st0 = initial_state(c)
    terminal = 0
    states = set()
    stack = [st0]
    while stack:
        st = stack.pop()
        key = (st.p0, st.p1, st.turn)
        if key in states:
            continue
        states.add(key)
        if st.result != ONGOING:
            continue
        for a in legal_actions(c, st):
            stack.append(step(c, st, a))
    assert len(states) == 5478
    # count terminal game histories: path enumeration

    def rec(st):
        nonlocal terminal
        if st.result != ONGOING:
            terminal += 1
            return
        for a in legal_actions(c, st):
            rec(step(c, st, a))

    rec(st0)
    assert terminal == 255168


def test_row_win_and_draw():
    rs = BUILTINS["tic_tac_toe"]
    c, st = play_sequence(rs, [0, 3, 1, 4, 2])  # X: 0,1,2
    assert st.result == 0
    assert legal_actions(c, st) == []


def test_misere_line_loses():
    rs = BUILTINS["misere_tic_tac_toe"]
    c, st = play_sequence(rs, [0, 3, 1, 4, 2])
    assert st.result == 1


def test_gravity_places_lowest_empty():
    rs = normalize(
        make_program(
            width=3,
            height=3,
            k=3,
            mode="place",
            placement="gravity",
            max_turns=18,
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    # bottom row cells are 6, 7, 8
    assert legal_actions(c, st) == [6, 7, 8]
    st = step(c, st, 8)  # P0 drops into column 2 bottom (cell 8)
    assert st.p1 & (1 << 8) == 0 and st.p0 & (1 << 8)
    acts = legal_actions(c, st)
    assert 8 not in acts and 5 in acts


def test_custodian_capture():
    rs = normalize(
        make_program(
            width=4,
            height=4,
            k=3,
            mode="place",
            placement="gravity",
            capture="custodian",
            max_turns=32,
        )
    )
    # custodian with gravity is allowed; build a row: P0 at 0, P1 at 1, P0 at 2 captures 1
    c = compile_rules(rs)
    st = initial_state(c)
    # use a manual board via actions: gravity forces bottom row; use gravity off instead
    rs = normalize(
        make_program(width=4, height=4, k=3, mode="place", placement="any", capture="custodian", max_turns=32)
    )
    c = compile_rules(rs)
    st = initial_state(c)
    for a in [0, 1, 2]:
        st = step(c, st, a)
    # P1 placed at 1; P0 at 0 and 2 brackets it -> removed
    assert st.p0 & (1 << 1) == 0 and st.p1 & (1 << 1) == 0
    assert st.p0 & (1 << 0) and st.p0 & (1 << 2)


def test_flip_capture():
    rs = normalize(
        make_program(
            width=4, height=4, k=4, mode="place", placement="any", capture="flip", max_turns=32
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    # P0 at 0, P1 at 1, P0 at 2 -> cell 1 flips to P0
    for a in [0, 1, 2]:
        st = step(c, st, a)
    assert st.p0 & (1 << 1) and not (st.p1 & (1 << 1))


def test_replacement_and_move():
    rs = normalize(
        make_program(
            width=4,
            height=4,
            win_type="group",
            k=4,
            mode="both",
            placement="any",
            movement="step",
            capture="replacement",
            max_turns=32,
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    st = step(c, st, 0)  # P0 at 0
    st = step(c, st, 1)  # P1 at 1
    # P0 can place on 1 (replacement) and move 0 -> 1
    acts = legal_actions(c, st)
    assert 1 in acts  # place-replace
    assert c.n + 0 * c.n + 1 in acts  # move-replace
    nxt = step(c, st, 1)
    assert nxt.p0 & (1 << 1) and not (nxt.p1 & (1 << 1))


def test_slide_movement_blocked_by_stones():
    rs = normalize(
        make_program(
            width=4,
            height=4,
            win_type="group",
            k=4,
            mode="move",
            movement="slide",
            initial="corners",
            max_turns=32,
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    acts = legal_actions(c, st)
    # P0 at top-left (0): can slide right and down (3 + 3 destinations)
    p0_moves = [a for a in acts if a < c.swap_action]
    assert len(p0_moves) == 6
    assert c.n + 0 * c.n + 3 in p0_moves


def test_pie_rule_swap():
    rs = normalize(
        make_program(width=3, height=3, k=3, mode="place", pie_rule=True, max_turns=18)
    )
    c = compile_rules(rs)
    st = initial_state(c)
    st = step(c, st, 4)  # P0 center
    acts = legal_actions(c, st)
    assert c.swap_action in acts
    swapped = step(c, st, c.swap_action)
    # P1 now owns the center stone; P0 to move with no stones
    assert swapped.p1 & (1 << 4) and not (swapped.p0 & (1 << 4))
    assert swapped.turn == 0
    # swap is no longer available
    assert c.swap_action not in legal_actions(c, swapped)


def test_threefold_repetition_is_draw():
    rs = normalize(
        make_program(
            width=3,
            height=3,
            k=3,
            mode="move",
            movement="any",
            initial="corners",
            max_turns=36,
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    a = c.n + 0 * c.n + 1
    b = c.n + 8 * c.n + 7
    moves = [a, b, c.n + 1 * c.n + 0, c.n + 7 * c.n + 8]
    for _ in range(2):
        for m in moves:
            assert st.result == ONGOING
            st = step(c, st, m)
    assert st.result == DRAW


def test_max_turns_draw():
    rs = normalize(
        make_program(
            width=3,
            height=3,
            k=3,
            mode="place",
            max_turns=9,
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    # draw board: X O X / X O O / O X X
    st = step(c, st, 0)
    # max_turns is checked before the final move can be considered terminal
    seq = [1, 2, 4, 3, 5, 7, 6, 8]
    for m in seq[:-1]:
        st = step(c, st, m)
    st = step(c, st, seq[-1])
    assert st.result == DRAW


def test_majority_win_and_group_win():
    rs = normalize(
        make_program(width=3, height=3, win_type="majority", mode="place", max_turns=18)
    )
    c, st = play_sequence(rs, [0, 3, 1, 4, 2])
    # continue to a full board
    for m in [5, 6, 7, 8]:
        st = step(c, st, m)
    assert st.result == 0
    # group win: 3 connected orthogonally
    rs2 = normalize(
        make_program(width=4, height=4, win_type="group", k=3, mode="place", max_turns=32)
    )
    c2, st2 = play_sequence(rs2, [0, 10, 1, 11, 4])  # P0 cells 0,1,4 connected
    assert st2.result == 0


def test_asymmetric_goal_lengths():
    c = compile_rules(BUILTINS["unequal_lines_5x5"])
    st = initial_state(c)
    # X gets four in a row at 20,22,23,24 (not contiguous) while O builds 0,1,2,3
    for a in [20, 0, 22, 1, 23, 2, 24, 3]:
        st = step(c, st, a)
    assert st.result == ONGOING  # O has four in a row but needs five
    st = step(c, st, 14)  # X still no four-line
    assert st.result == ONGOING
    st = step(c, st, 4)  # O completes five in row 0
    assert st.result == 1


def test_asymmetric_directions():
    c = compile_rules(BUILTINS["directional_lines_5x5"])
    st = initial_state(c)
    for a in [0, 5, 1, 10, 2, 15, 3]:  # X horizontal four -> wins
        st = step(c, st, a)
    assert st.result == 0
    st = initial_state(c)
    # X places scattered stones; O gets four vertical cells 0,5,10,15
    for a in [2, 0, 4, 5, 6, 10, 8, 15]:
        st = step(c, st, a)
    assert st.result == 1


def test_asymmetric_capture_and_movement_and_misere():
    from autogamer.engine.game import State, position_key
    from tests.program_helpers import player_spec, with_player_rules

    # X flips, O does not
    rs = with_player_rules(
        make_program(width=4, height=4, k=4, directions=("h", "v", "d1", "d2"), mode="place", max_turns=32),
        player_spec(k=4, directions=("h", "v", "d1", "d2"), placement="any", capture="flip"),
        player_spec(k=4, directions=("h", "v", "d1", "d2"), placement="any", capture=None),
    )
    c = compile_rules(rs)
    # O to move: O at 0, X at 1, O places 2 -> no flip
    key = position_key(c, 1 << 1, 1 << 0, 1)
    st = State(1 << 1, 1 << 0, 1, 2, (key,), ONGOING)
    nxt = step(c, st, 2)
    assert nxt.p0 & (1 << 1) and not (nxt.p1 & (1 << 1))
    # X to move: X at 0, O at 1, X places 2 -> flips 1
    key = position_key(c, 1 << 0, 1 << 1, 0)
    st = State(1 << 0, 1 << 1, 0, 2, (key,), ONGOING)
    nxt = step(c, st, 2)
    assert nxt.p0 & (1 << 1) and not (nxt.p1 & (1 << 1))

    # X may only place; O may only move step-wise; initial corners one stone each
    rs2 = with_player_rules(
        make_program(
            width=4, height=4, k=4, directions=("h", "v", "d1", "d2"),
            mode="both", initial="corners", max_turns=32,
        ),
        player_spec(k=4, directions=("h", "v", "d1", "d2"), placement="any", movement=None),
        player_spec(k=4, directions=("h", "v", "d1", "d2"), placement=None, movement="step"),
    )
    c2 = compile_rules(rs2)
    st2 = initial_state(c2)
    acts0 = legal_actions(c2, st2)
    assert acts0 and all(a < c2.n for a in acts0)  # X placement only
    st2 = step(c2, st2, 5)  # X places
    acts1 = legal_actions(c2, st2)
    assert len(acts1) == 2 and all(a >= c2.n and a < c2.swap_action for a in acts1)

    # asymmetric misere: X completing a line loses, O completing one wins
    rs3 = with_player_rules(
        make_program(width=3, height=3, k=3, directions=("h", "v", "d1", "d2"), mode="place", max_turns=18),
        player_spec(k=3, directions=("h", "v", "d1", "d2"), placement="any", misere=True),
        player_spec(k=3, directions=("h", "v", "d1", "d2"), placement="any", misere=False),
    )
    c3 = compile_rules(rs3)
    st3 = initial_state(c3)
    for a in [0, 4, 1, 5, 2]:  # X completes row 0 -> loses
        st3 = step(c3, st3, a)
    assert st3.result == 1
    st4 = initial_state(c3)
    for a in [0, 3, 1, 4, 8, 5]:  # O completes row 1 -> wins
        st4 = step(c3, st4, a)
    assert st4.result == 1


def test_validate_rejects_invalid_asymmetric_rulesets():
    from tests.program_helpers import player_spec, with_player_rules
    from tests.program_helpers import structural_errors

    base = make_program(width=4, height=4, mode="place", max_turns=32)
    bad_place = with_player_rules(
        base,
        player_spec(k=3, directions=("h",), placement="any"),
        player_spec(k=3, directions=("h",), placement=None),
    )
    assert any("placement" in e for e in structural_errors(bad_place))
    bad_major = with_player_rules(
        make_program(width=3, height=3, win_type="majority", mode="place", max_turns=18),
        player_spec(win_type="majority", k=0, directions=(), placement="any", misere=True),
        player_spec(win_type="majority", k=0, directions=(), placement="any", misere=False),
    )
    assert any("misere" in e for e in structural_errors(bad_major))
    mixed_win = with_player_rules(
        make_program(width=4, height=4, mode="place", max_turns=32),
        player_spec(win_type="line", k=3, directions=("h",), placement="any"),
        player_spec(win_type="group", k=3, directions=(), placement="any"),
    )
    assert any("win_type" in e for e in structural_errors(mixed_win))


def test_simple_chess_piece_moves_and_captures():
    c = compile_rules(BUILTINS["simple_chess"])
    st = initial_state(c)
    acts = legal_actions(c, st)
    assert len(acts) == 12  # 8 one-step pawn moves + 4 knight moves
    # white pawn at cell 48 (row 6, col 0) moves one step up to cell 40
    assert c.n + 48 * c.n + 40 in acts
    assert c.n + 48 * c.n + 32 not in acts  # no double-step
    # black pawn at cell 8 (row 1, col 0) moves down to cell 16 after white's move
    st2 = step(c, st, c.n + 48 * c.n + 40)
    acts2 = legal_actions(c, st2)
    assert c.n + 8 * c.n + 16 in acts2
    # pawn cannot capture straight ahead and no promotion move kind exists: only move action range
    assert all(c.n <= a < c.swap_action for a in acts)

    # knight jump and pawn diagonal capture in a crafted small position
    from autogamer.engine.game import State

    # use simple_chess board: white pawn on (2,4)=34, black piece on (3,3)=27
    key = 0
    p0 = (1 << 34) | (1 << 4)
    p1 = (1 << 27) | (1 << 60)
    pieces0 = (0, 0, 0, 0, 0, 0)
    pieces1 = (0, 0, 0, 0, 0, 0)
    # K index 0 is royal in sorted piece order B,K,N,P,Q,R -> need actual order
    idx = {pid: i for i, pid in enumerate(c.piece_ids)}
    p0_list = [0] * len(c.piece_ids)
    p1_list = [0] * len(c.piece_ids)
    p0_list[idx["K"]] |= 1 << 4
    p0_list[idx["P"]] |= 1 << 34
    p1_list[idx["K"]] |= 1 << 60
    p1_list[idx["P"]] |= 1 << 27
    stc = State(
        sum(p0_list), sum(p1_list), 0, 0, (), ONGOING, tuple(p0_list), tuple(p1_list)
    )
    acts_c = legal_actions(c, stc)
    capture = c.n + 34 * c.n + 27
    assert capture in acts_c
    nxt = step(c, stc, capture)
    assert not ((nxt.p1 >> 27) & 1)
    assert (nxt.p0 >> 27) & 1
    assert nxt.result == ONGOING


def test_piece_royal_capture_no_moves_and_move_limit():
    from tests.program_helpers import move_pattern, piece_def
    from autogamer.engine.game import DRAW, State

    # rook captures the enemy royal piece -> immediate win
    rs = make_program(
        width=4, height=4, mode="pieces", win_type="royal", repetition_limit=None, max_turns=32,
        pieces=(
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=True),
            piece_def("R", (move_pattern(rays=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=False),
        ),
        initial_pieces=((0, 0, "K"), (0, 12, "R"), (1, 15, "K")),
    )
    c = compile_rules(rs)
    st = initial_state(c)
    capture = c.n + 12 * c.n + 15
    assert capture in legal_actions(c, st)
    nxt = step(c, st, capture)
    assert nxt.result == 0
    assert not ((nxt.p1 >> 15) & 1)

    # a player with no legal moves loses (no stalemate draw)
    rs2 = make_program(
        width=3, height=3, mode="pieces", win_type="royal", repetition_limit=None, max_turns=18,
        blocked=(1, 3, 4),
        pieces=(
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=True),
        ),
        initial_pieces=((1, 0, "K"), (0, 8, "K")),
    )
    c2 = compile_rules(rs2)
    st2 = initial_state(c2)
    acts = legal_actions(c2, st2)
    assert acts  # X can move from the corner
    nxt2 = step(c2, st2, acts[0])
    assert nxt2.result == 0  # O is trapped and has no legal moves

    # only the move limit draws; repeating positions does not
    rs3 = make_program(
        width=4, height=4, mode="pieces", win_type="royal", repetition_limit=None, max_turns=6,
        pieces=(
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))),), royal=True),
        ),
        initial_pieces=((0, 0, "K"), (1, 15, "K")),
    )
    c3 = compile_rules(rs3)
    st3 = initial_state(c3)
    seq = [
        c3.n + 0 * c3.n + 5,
        c3.n + 15 * c3.n + 10,
        c3.n + 5 * c3.n + 0,
        c3.n + 10 * c3.n + 15,
        c3.n + 0 * c3.n + 5,
        c3.n + 15 * c3.n + 10,
    ]
    for i, a in enumerate(seq):
        assert a in legal_actions(c3, st3)
        st3 = step(c3, st3, a)
        if i < len(seq) - 1:
            assert st3.result == ONGOING  # repeated positions do not end the game
    assert st3.result == DRAW


def test_place_then_move_phase_switch():
    # placement phase: while any empty cell is available, only placements are legal
    rs = normalize(
        make_program(
            width=4, height=4, win_type="group", k=4, mode="place_then_move",
            placement="any", movement="step", capture="replacement", initial="corners", max_turns=64,
        )
    )
    c = compile_rules(rs)
    st = initial_state(c)
    acts = legal_actions(c, st)
    assert acts and all(a < c.n for a in acts)  # placements only
    assert c.n + 0 * c.n + 1 not in acts  # no movement action yet

    # movement phase: P0's stone at the corner is sealed in by blockers, so it
    # has no adjacent placement; movement unlocks even though empty cells remain.
    rs_move = normalize(
        make_program(
            width=3, height=3, win_type="group", k=4, mode="place_then_move",
            placement="adjacent_own", movement="any", initial="corners",
            blocked=(1, 3, 4), max_turns=18,
        )
    )
    c2 = compile_rules(rs_move)
    st2 = initial_state(c2)
    acts2 = legal_actions(c2, st2)
    assert acts2 and all(c2.n <= a < c2.swap_action for a in acts2)  # movement only
    assert c2.n + 0 * c2.n + 2 in acts2


def test_validation_filters_trivial_and_degenerate():
    # immediate win: checkerboard 4x4 with k=3 h/v and replacement movement
    rs = normalize(
        make_program(
            width=4,
            height=4,
            k=3,
            directions=("h", "v"),
            mode="move",
            movement="step",
            capture="replacement",
            initial="checker",
            max_turns=64,
        )
    )
    ok, errs, _ = validate_ruleset(rs, playouts=8, seed=0)
    assert not ok and any("immediate" in e for e in errs)
    # stalled movement game on an empty-ish board: random playouts run to limit
    stall = normalize(
        make_program(
            width=3,
            height=3,
            win_type="group",
            k=4,
            directions=(),
            mode="move",
            movement="step",
            initial="corners",
            max_turns=12,
        )
    )
    ok, errs, stats = validate_ruleset(stall, playouts=10, seed=0)
    assert not ok or stats["hit_limit_rate"] < 0.8
    # all builtins pass
    for name, rs in BUILTINS.items():
        ok, errs, _ = validate_ruleset(rs, playouts=12, seed=2)
        assert ok, (name, errs)


def test_random_rulesets_play_without_crashing():
    from autogamer.rules.program_ops import random_program

    rng = np.random.default_rng(7)
    n = 0
    for _ in range(40):
        rs = random_program(rng)
        c = compile_rules(rs)
        assert c.action_space == action_space_size(c.n)
        st = initial_state(c)
        ok, errs, stats = validate_ruleset(rs, playouts=6, seed=0)
        # either rejected cleanly or random playouts terminate
        assert isinstance(ok, bool)
        n += 1
    assert n == 40
