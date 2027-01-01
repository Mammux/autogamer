import numpy as np
import pytest

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.engine.game import _piece_legal_actions
from autogamer.search.coverage import record_features
from autogamer.rules import move_pattern, piece_def
from autogamer.learn.features import feature_shapes, batch_features
from autogamer.play_page import render_play_page
from autogamer.rules import BUILTINS, build_program, player_spec
from autogamer.rules.program import canonical_program, program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_ops import (
    _base_of,
    _op_graph_edges,
    _op_resize,
    _op_topology,
    random_program,
)
from autogamer.rules.program_canonical import (
    all_program_symmetries,
    canonicalize_program,
    symmetry_key,
)
from autogamer.rules.program_validate import structural_program_errors
from autogamer.rules.search_mutate import propose_program_mutation
from tests.test_mechanics import _assert_js_matches, _js_state


def _record(prog):
    return {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": program_summary(prog),
        "valid": True,
    }


def _edge_set():
    return [
        [0, 1], [1, 2], [2, 5], [5, 8], [0, 3], [3, 6], [6, 7], [7, 8],
        [1, 4], [4, 7], [3, 4], [4, 5],
    ]


def _hex_line():
    return build_program(
        width=4, height=4, topology="hex", win_type="line", k=3,
        directions=("h", "d1", "d2"), mode="place", max_turns=16,
    )


def _graph_connect():
    p0 = player_spec(win_type="connect", connect_from=[0], connect_to=[8], placement="any")
    p1 = player_spec(win_type="connect", connect_from=[0], connect_to=[8], placement="any")
    return build_program(
        width=3, height=3, topology="graph", edges=_edge_set(), win_type="connect",
        p0_rules=p0, p1_rules=p1, max_turns=18,
    )


def test_hex_engine_lines_capture_go_and_js_parity():
    prog = _hex_line()
    assert structural_program_errors(prog) == []
    assert "topology=hex" in program_summary(prog)
    assert prog["board"]["topology"] == "hex"
    c = compile_rules(prog)
    assert c.topology == "hex"
    assert c.ortho_nbrs[0] == (1, 4)
    assert len(c.ortho_nbrs[5]) == 6
    # horizontal top-row win for X: 0, 1, 2; O plays 4, 5
    seq = [0, 4, 1, 5, 2]
    st = initial_state(c)
    for a in seq:
        st = step(c, st, a)
    assert st.result == 0
    _assert_js_matches(c, _js_state(prog, seq), st)

    cap = build_program(
        width=4, height=4, topology="hex", win_type="majority", mode="place",
        capture="custodian", max_turns=16,
    )
    assert structural_program_errors(cap) == []
    cc = compile_rules(cap)
    stc = initial_state(cc)
    for a in (1, 2, 3):
        stc = step(cc, stc, a)
    assert not (stc.p0 & (1 << 2)) and not (stc.p1 & (1 << 2))  # bracketed O at 2 removed
    _assert_js_matches(cc, _js_state(cap, [1, 2, 3]), stc)

    go = build_program(
        width=4, height=4, topology="hex", mode="go", win_type="area", komi=0.5, max_turns=60
    )
    assert structural_program_errors(go) == []
    cg = compile_rules(go)
    assert len(legal_actions(cg, initial_state(cg))) == 17
    stg = initial_state(cg)
    for a in (0, 1, 4, 5, 15):
        stg = step(cg, stg, a)
    _assert_js_matches(cg, _js_state(go, [0, 1, 4, 5, 15]), stg)


def test_hex_validation_and_features():
    assert structural_program_errors(
        build_program(width=4, height=4, topology="hex", win_type="line", k=3,
                      directions=("h", "v"), mode="place", max_turns=16)
    )
    assert structural_program_errors(
        build_program(width=4, height=4, topology="hex", win_type="line", k=3,
                      directions=("h",), mode="place", placement="gravity", max_turns=16)
    )
    assert structural_program_errors(
        build_program(width=4, height=4, topology="hex", win_type="group", k=3,
                      mode="move", initial="checker", max_turns=16)
    )
    prog = _hex_line()
    c = compile_rules(prog)
    assert feature_shapes(c)[1] == 3 + 17 + 2
    x, s = batch_features(c, [initial_state(c)])
    assert x.shape == (1, 5, 4, 4)
    assert list(s[0, -2:]) == [1.0, 0.0]


def test_graph_engine_connect_group_go_and_js_parity():
    prog = _graph_connect()
    assert structural_program_errors(prog) == []
    assert "topology=graph" in program_summary(prog)
    c = compile_rules(prog)
    assert c.ortho_nbrs[0] == (1, 3)
    assert c.ortho_nbrs[4] == (1, 3, 5, 7)
    seq = [0, 3, 1, 6, 2, 7, 5, 4, 8]
    st = initial_state(c)
    for a in seq:
        assert a in legal_actions(c, st)
        st = step(c, st, a)
    assert st.result == 0
    _assert_js_matches(c, _js_state(prog, seq), st)

    gg = build_program(
        width=3, height=3, topology="graph", edges=_edge_set(), win_type="group",
        k=3, mode="place", max_turns=18,
    )
    assert structural_program_errors(gg) == []
    cg = compile_rules(gg)
    stg = initial_state(cg)
    for a in (0, 2, 1, 5, 3):
        stg = step(cg, stg, a)
    assert stg.result == 0  # X owns the connected group 0-1-3
    _assert_js_matches(cg, _js_state(gg, [0, 2, 1, 5, 3]), stg)

    ggo = build_program(
        width=3, height=3, topology="graph", edges=_edge_set(), mode="go",
        win_type="area", max_turns=40,
    )
    assert structural_program_errors(ggo) == []
    cgo = compile_rules(ggo)
    stgo = initial_state(cgo)
    for a in (0, 1, 2, 3, 5):
        stgo = step(cgo, stgo, a)
    _assert_js_matches(cgo, _js_state(ggo, [0, 1, 2, 3, 5]), stgo)
    x, s = batch_features(c, [initial_state(c)])
    assert x.shape == (1, 5, 3, 3)
    assert list(s[0, -2:]) == [0.0, 1.0]


def test_graph_line_race_and_capture_engine_js_parity():
    gl = build_program(
        width=3, height=3, topology="graph", edges=_edge_set(), win_type="line",
        k=3, directions=(), mode="place", max_turns=18,
    )
    c = compile_rules(gl)
    st = initial_state(c)
    # X builds the graph path 0-1-4 while O plays elsewhere
    for a in (0, 3, 1, 6, 4):
        st = step(c, st, a)
    assert st.result == 0
    _assert_js_matches(c, _js_state(gl, [0, 3, 1, 6, 4]), st)

    race = BUILTINS["graph_race_3x3"]
    assert structural_program_errors(race) == []
    cr = compile_rules(race)
    str0 = initial_state(cr)
    assert str0.p0 & (1 << 0) and str0.p1 & (1 << 8)
    acts = legal_actions(cr, str0)
    assert 0 in acts or 1 in acts  # placement / drop-style place actions
    assert 9 + 0 * 9 + 1 in acts and 9 + 0 * 9 + 3 in acts  # initial corner moves
    seq = [9 + 0 * 9 + 1, 9 + 8 * 9 + 5, 9 + 1 * 9 + 4, 9 + 5 * 9 + 4]
    st = str0
    for a in seq:
        assert a in legal_actions(cr, st)
        st = step(cr, st, a)
    # O's replacement capture removed X's stone on cell 4
    assert st.p1 & (1 << 4)
    assert not (st.p0 & (1 << 4))
    _assert_js_matches(cr, _js_state(race, seq), st)
    assert "3-path" in program_summary(race)
    assert "graph_line" in record_features({"program": race})


def test_hex_piece_mode_engine_js_and_mutations():
    prog = BUILTINS["hex_chess_4x4"]
    assert structural_program_errors(prog) == []
    assert "topology=hex" in program_summary(prog)
    c = compile_rules(prog)
    assert c.topology == "hex" and c.piece_mode
    st = initial_state(c)
    assert st.result == -1
    seq = []
    for _ in range(4):
        acts = legal_actions(c, st)
        a = sorted(acts)[0]
        seq.append(a)
        st = step(c, st, a)
    _assert_js_matches(c, _js_state(prog, seq), st)
    # piece features retain channel layout and add the topology scalar pair
    assert feature_shapes(c)[1] == 3 + 17 + 2
    # hex line piece objective validates and detects a hex path
    linep = build_program(
        width=4, height=4, topology="hex", mode="pieces", win_type="line",
        k=3, directions=("h", "d1", "d2"), placement=None, movement=None,
        capture=None, pieces=(piece_def("K", (move_pattern(steps=((1, 0),)),), royal=True),),
        initial_pieces=((0, 0, "K"), (1, 15, "K")), max_turns=64, repetition_limit=None,
    )
    assert structural_program_errors(linep) == []
    # graph pieces remain unsupported
    assert any(
        "square/hex" in e
        for e in structural_program_errors(
            build_program(
                width=3, height=3, topology="graph", edges=_edge_set(), mode="pieces",
                win_type="royal", placement=None, movement=None, capture=None,
                pieces=(piece_def("K", (move_pattern(steps=((1, 0),)),), royal=True),),
                initial_pieces=((0, 0, "K"), (1, 8, "K")), max_turns=32,
                repetition_limit=None,
            )
        )
    )
    # topology mutation converts piece programs between square and hex
    for seed in range(20):
        cand = _op_topology(_base_of(prog), np.random.default_rng(seed))
        if cand is not None:
            assert structural_program_errors(cand) == []
            assert cand["board"].get("topology") in (None, "square", "hex")
            break
    else:
        pytest.fail("expected a valid piece topology mutation")


def test_graph_validation_restrictions():
    edges = _edge_set()
    # graph line objectives are simple paths along explicit edges
    gl = build_program(
        width=3, height=3, topology="graph", edges=edges, win_type="line",
        k=3, directions=(), mode="place", max_turns=18,
    )
    assert structural_program_errors(gl) == []
    assert any(
        "graph line k must be <= 4" in e
        for e in structural_program_errors(
            build_program(width=3, height=3, topology="graph", edges=edges,
                          win_type="line", k=5, directions=(), mode="place", max_turns=18)
        )
    )
    assert structural_program_errors(
        build_program(width=3, height=3, topology="graph", edges=edges, win_type="majority",
                      mode="move", movement="slide", initial="none", max_turns=18)
    )
    # graph initial setups and step/replacement movement are supported
    race = build_program(
        width=3, height=3, topology="graph", edges=edges, win_type="line", k=3,
        directions=(), mode="move", placement=None, movement="step",
        capture="replacement", initial="corners", max_turns=32,
    )
    assert structural_program_errors(race) == []
    assert structural_program_errors(
        build_program(width=3, height=3, topology="graph", edges=edges, win_type="majority",
                      mode="place", placement="gravity", max_turns=18)
    )
    # connect needs explicit terminals on graph
    assert any(
        "explicit connect_from and connect_to" in e
        for e in structural_program_errors(
            build_program(width=3, height=3, topology="graph", edges=edges,
                          win_type="connect", mode="place", max_turns=18)
        )
    )
    # structural graph errors
    assert any(
        "self-loop" in e or "isolated" in e or "connected" in e or "duplicate" in e
        for e in structural_program_errors(
            build_program(width=3, height=3, topology="graph", edges=[[0, 0], [0, 1]],
                          win_type="majority", mode="place", max_turns=18)
        )
    )
    assert structural_program_errors(
        build_program(width=3, height=3, topology="graph", edges=[[0, 1]],
                      win_type="majority", mode="place", max_turns=18)
    )


def test_topology_mutations_and_random_programs():
    base = _base_of(BUILTINS["three_in_row_4x4"])
    rng = np.random.default_rng(0)
    hexp = None
    graphp = None
    for _ in range(80):
        out = _op_topology(base, rng)
        if out is None:
            continue
        topo = out["board"].get("topology", "square")
        if topo == "hex" and hexp is None:
            hexp = out
        if topo == "graph" and graphp is None:
            graphp = out
        if hexp is not None and graphp is not None:
            break
    assert hexp is not None and graphp is not None
    assert not structural_program_errors(hexp)
    assert not structural_program_errors(graphp)
    assert graphp["board"]["edges"]
    changed = _op_graph_edges(_base_of(graphp), np.random.default_rng(3))
    assert changed is not None and not structural_program_errors(changed)

    hex_line = _hex_line()
    produced = 0
    for i in range(20):
        res = propose_program_mutation(hex_line, np.random.default_rng(i))
        if res is not None:
            assert not structural_program_errors(res[0])
            produced += 1
    assert produced >= 10

    for i in range(20):
        q = random_program(np.random.default_rng(100 + i))
        assert not structural_program_errors(q)


def test_piece_push_action_filter_and_coverage_and_viability():
    piece = piece_def(
        "P",
        (
            move_pattern(rays=((1, 1),), capture="capture", displacement="push"),
            move_pattern(steps=((2, 2),), capture="capture", displacement="push"),
        ),
    )
    prog = build_program(
        width=5, height=5, mode="pieces", win_type="majority", placement=None,
        movement=None, capture=None, pieces=(piece,),
        initial_pieces=((0, 0, "P"), (1, 12, "P"), (1, 18, "P")),
        max_turns=40, repetition_limit=None,
    )
    c = compile_rules(prog)
    st = initial_state(c)
    acts = _piece_legal_actions(c, st)
    # action 0->12 would push via the ray onto occupied cell 18; only the
    # step pattern could push to 24, but the stored effect uses the ray cell,
    # so the engine must not offer that action.
    assert (25 + 0 * 25 + 12) not in acts
    # coverage now recognises explicit piece layouts as initial:pieces
    assert "initial:pieces" in record_features({"program": prog})

    from autogamer.rules.search_mutate import program_quick_viable

    immediate = build_program(
        width=3, height=3, win_type="goal", goal_cells=(4,), goal_mode="any",
        mode="place", max_turns=16,
    )
    assert program_quick_viable(immediate) is False
    assert program_quick_viable(_hex_line()) is True


def test_special_canonicalization_and_graph_resize():
    # Authored program identity/canonical JSON is unchanged for builtins, while
    # the search/audit symmetry key collapses equivalent Go/piece transforms.
    go = BUILTINS["mini_go_7x7"]
    assert canonicalize_program(go) == canonical_program(go)
    go_syms = all_program_symmetries(go, include_special=True)
    assert len(go_syms) >= 2
    assert len({symmetry_key(s) for s in go_syms}) == 1
    chess = BUILTINS["simple_chess"]
    assert canonicalize_program(chess) == canonical_program(chess)
    chess_syms = all_program_symmetries(chess, include_special=True)
    assert len(chess_syms) >= 1
    assert len({symmetry_key(s) for s in chess_syms}) == 1
    assert symmetry_key(chess) == symmetry_key(canonicalize_program(chess))
    # Graph resize remaps nodes/edges and produces valid graphs where possible
    graph = _graph_connect()
    made = 0
    for i in range(30):
        out = _op_resize(_base_of(graph), np.random.default_rng(i))
        if out is not None:
            assert out["board"].get("topology") == "graph"
            assert not structural_program_errors(out)
            made += 1
    assert made >= 1


def test_play_page_renders_hex_and_graph():
    hex_text = render_play_page(_record(_hex_line()), run_name="demo")
    assert "hex grid" in hex_text and "topology" in hex_text
    graph_text = render_play_page(_record(_graph_connect()), run_name="demo")
    assert "graph with 9 indexed cells and 12 edges" in graph_text
    assert "designated terminal cells" in graph_text
    assert "board-topology-graph" in graph_text
