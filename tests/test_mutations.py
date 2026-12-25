from collections import Counter

import numpy as np

from autogamer.engine import compile_rules, initial_state, legal_actions, position_key, step
from autogamer.engine.game import DRAW, ONGOING, State
from autogamer.eval.evaluate import EvalConfig
from autogamer.rules import (
    BUILTINS,
    build_program,
    move_pattern,
    piece_def,
    player_spec,
    with_player_specs,
)
from autogamer.rules.program import canonical_program, program_hash
from autogamer.rules.program_ops import (
    _base_of,
    _op_convert_family,
    _op_go_objective,
    _op_objective_expr,
    _op_piece_objective,
    _op_piece_set,
    _op_piece_moves,
    _op_win_type,
    propose_program_base_mutation,
    random_program,
)
from autogamer.rules.program_validate import structural_program_errors
from autogamer.search import RunStore, SearchConfig, run_search


def _family(program):
    setup = program.get("setup") or {}
    mode = setup.get("mode")
    if mode == "go":
        return "go"
    if mode == "pieces" or setup.get("pieces"):
        return "pieces"
    return "classic"


def _is_asym_classic(program):
    players = program.get("players") or []
    return (
        _family(program) == "classic"
        and len(players) > 1
        and players[0] != players[1]
    )


def test_program_mutations_cover_families_and_features():
    rng = np.random.default_rng(11)
    classic = canonical_program(BUILTINS["tic_tac_toe"])
    go = canonical_program(BUILTINS["mini_go_7x7"])
    chess = canonical_program(BUILTINS["simple_chess"])

    c = Counter()
    for _ in range(120):
        out = propose_program_base_mutation(classic, rng)
        if out is None:
            continue
        cand, _ops = out
        assert structural_program_errors(cand) == []
        c[_family(cand)] += 1
        if _family(cand) == "classic":
            assert cand["players"][0]["win_type"] in (
                "line", "group", "majority", "connect", "expr", "goal", "territory"
            )
    assert c["classic"] > 20 and c["go"] > 0 and c["pieces"] > 0

    cg = Counter()
    komis, kos, go_wins, suicides, passes = set(), set(), set(), set(), set()
    for _ in range(120):
        out = propose_program_base_mutation(go, rng)
        if out is None:
            continue
        cand, _ops = out
        assert structural_program_errors(cand) == []
        fam = _family(cand)
        cg[fam] += 1
        if fam == "go":
            setup = cand["setup"]
            komis.add(setup["komi"])
            kos.add(setup["ko_rule"])
            go_wins.add(cand["players"][0]["win_type"])
            suicides.add(setup["allow_suicide"])
            passes.add(setup["passes_to_end"])
    assert cg["go"] > 20 and cg["pieces"] > 0 and cg["classic"] > 0
    assert len(komis) > 1 and len(kos) > 1 and len(go_wins) > 1
    assert len(suicides) == 2 and len(passes) > 1

    cc = Counter()
    piece_wins, piece_ids, relative_seen, royal_flags = set(), set(), False, set()
    for _ in range(120):
        out = propose_program_base_mutation(chess, rng)
        if out is None:
            continue
        cand, _ops = out
        assert structural_program_errors(cand) == []
        fam = _family(cand)
        cc[fam] += 1
        if fam == "pieces":
            piece_wins.add(cand["players"][0]["win_type"])
            pieces = cand["setup"]["pieces"]
            piece_ids.add(tuple(p["id"] for p in pieces))
            for piece in pieces:
                for pat in piece.get("moves", []):
                    relative_seen = relative_seen or bool(pat.get("relative"))
                royal_flags.add(bool(piece.get("royal")))
    assert cc["pieces"] > 20 and cc["go"] > 0 and cc["classic"] > 0
    assert len(piece_wins) >= 2 and len(piece_ids) > 3
    assert relative_seen and len(royal_flags) >= 2


def test_direct_program_operator_coverage():
    rng = np.random.default_rng(2)
    go = canonical_program(BUILTINS["mini_go_7x7"])
    base = _base_of(go)
    for _ in range(15):
        cand = _op_go_objective(base, rng)
        assert cand is not None and not structural_program_errors(cand)
        base = _base_of(cand)
    go_wins = {cand["players"][0]["win_type"]}
    for _ in range(60):
        cand = _op_go_objective(_base_of(go), rng)
        if cand:
            go_wins.add(cand["players"][0]["win_type"])
    assert len(go_wins) >= 2

    classic = canonical_program(BUILTINS["tic_tac_toe"])
    majority_seed = canonical_program(build_program(width=3, height=3, win_type="majority", mode="place", max_turns=18))
    wins = set()
    for seed in (classic, majority_seed):
        for _ in range(120):
            cand = _op_win_type(_base_of(seed), rng)
            if cand:
                wins.add(cand["players"][0]["win_type"])
    assert {"line", "group", "majority", "connect", "expr"}.issubset(wins)

    piece_base = canonical_program(BUILTINS["simple_chess"])
    for label, fn, seed in (
        ("moves", _op_piece_moves, piece_base),
        ("set", _op_piece_set, piece_base),
        ("obj", _op_piece_objective, piece_base),
        ("expr", _op_objective_expr, classic),
    ):
        result = None
        for _ in range(40):
            result = fn(_base_of(seed), rng)
            if result is not None and not structural_program_errors(result):
                break
            result = None
        assert result is not None, label
    exprd = _op_objective_expr(_base_of(classic), rng)
    assert exprd is not None and not structural_program_errors(exprd)
    assert exprd["players"][0]["win_type"] == "expr"
    for current in ("classic", "go", "pieces"):
        seed = {"classic": classic, "go": go, "pieces": piece_base}[current]
        for _ in range(20):
            converted = _op_convert_family(_base_of(seed), rng)
            if converted is not None:
                assert _family(converted) != current
                break


def test_random_program_covers_families_and_objectives():
    rng = np.random.default_rng(5)
    fams = Counter()
    go_wins, piece_wins, ko_rules, komis = set(), set(), set(), set()
    asym_classic = 0
    for _ in range(140):
        prog = random_program(rng)
        assert structural_program_errors(prog) == []
        fam = _family(prog)
        fams[fam] += 1
        if fam == "go":
            go_wins.add(prog["players"][0]["win_type"])
            ko_rules.add(prog["setup"]["ko_rule"])
            komis.add(prog["setup"]["komi"])
        elif fam == "pieces":
            piece_wins.add(prog["players"][0]["win_type"])
        elif _is_asym_classic(prog):
            asym_classic += 1
    assert fams["classic"] > 0 and fams["go"] > 0 and fams["pieces"] > 0
    assert len(go_wins) >= 2 and len(piece_wins) >= 2
    assert len(ko_rules) >= 1 and len(komis) >= 1
    assert asym_classic > 0


def test_mutated_programs_compile_and_play():
    rng = np.random.default_rng(21)
    seeds = [
        canonical_program(BUILTINS["tic_tac_toe"]),
        canonical_program(BUILTINS["mini_go_7x7"]),
        canonical_program(BUILTINS["simple_chess"]),
    ]
    checked = 0
    for seed in seeds:
        found = 0
        for _ in range(80):
            out = propose_program_base_mutation(seed, rng)
            if out is None:
                continue
            cand, _ops = out
            if structural_program_errors(cand):
                continue
            c = compile_rules(cand)
            st = initial_state(c)
            for _ in range(3):
                if st.result != ONGOING:
                    break
                acts = legal_actions(c, st)
                if not acts:
                    break
                st = step(c, st, acts[int(rng.integers(len(acts)))])
            assert st.result != ONGOING or st.ply <= 3
            found += 1
            checked += 1
            if found >= 6:
                break
        assert found > 0
    assert checked >= 18


def test_piece_and_go_combined_objectives():
    rs_line = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="line",
        k=3,
        directions=("h",),
        placement=None,
        movement=None,
        capture=None,
        max_turns=32,
        repetition_limit=None,
        pieces=(
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=True),
            piece_def(
                "Q",
                (
                    move_pattern(
                        rays=((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))
                    ),
                ),
            ),
        ),
        initial_pieces=((0, 0, "K"), (0, 1, "Q"), (0, 6, "Q"), (1, 15, "K")),
    )
    c = compile_rules(rs_line)
    st = initial_state(c)
    move = c.n + 6 * c.n + 2
    assert move in legal_actions(c, st)
    assert step(c, st, move).result == 0

    rs_maj = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        max_turns=4,
        repetition_limit=None,
        pieces=(piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=False),),
        initial_pieces=((0, 0, "K"), (0, 1, "K"), (1, 15, "K")),
    )
    c2 = compile_rules(rs_maj)
    p0 = (1 << 0) | (1 << 1)
    p1 = 1 << 15
    st2 = State(p0, p1, 0, 0, (), ONGOING, (p0,), (p1,))
    for _ in range(4):
        if st2.result != ONGOING:
            break
        acts = legal_actions(c2, st2)
        chosen = None
        for a in acts:
            ns = step(c2, st2, a)
            if ns.p1 != 0:
                chosen = a
                break
        assert chosen is not None
        st2 = step(c2, st2, chosen)
    assert st2.ply == 4 and st2.result == 0

    rg = build_program(
        width=3,
        height=3,
        mode="go",
        win_type="line",
        k=3,
        directions=("h",),
        placement=None,
        movement=None,
        capture=None,
        komi=0.5,
        max_turns=18,
        repetition_limit=None,
    )
    cg = compile_rules(rg)
    stg = State((1 << 0) | (1 << 1), 0, 0, 2, (position_key(cg, 3, 0, 0),), ONGOING)
    assert 2 in legal_actions(cg, stg)
    assert step(cg, stg, 2).result == 0

    rgm = build_program(
        width=3,
        height=3,
        mode="go",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        komi=0.0,
        max_turns=18,
        repetition_limit=None,
    )
    cgm = compile_rules(rgm)
    st = State(1 << 0, 0, 0, 0, (position_key(cgm, 1, 0, 0),), ONGOING)
    st = step(cgm, st, cgm.pass_action)
    st = step(cgm, st, cgm.pass_action)
    assert st.result == 0

    st = State(1 << 0, 1 << 2, 0, 0, (position_key(cg, 1, 4, 0),), ONGOING)
    st = step(cg, st, cg.pass_action)
    st = step(cg, st, cg.pass_action)
    assert st.result == 1


def test_search_uses_family_profiles_and_reaches_special_families(tmp_path):
    tiny = dict(
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        use_solver=False,
        playouts=4,
        train_overrides={"games_per_round": 8, "updates_per_round": 2},
    )
    go_proxy = EvalConfig(fidelity="proxy", rounds=3, **{k: v for k, v in tiny.items() if k != "rounds"})
    go_full = EvalConfig(fidelity="full", rounds=3, **{k: v for k, v in tiny.items() if k != "rounds"})
    d1 = str(tmp_path / "go-seed")
    cfg1 = SearchConfig(
        budget_seconds=60,
        seed=0,
        builtins=["mini_go_7x7"],
        seed_full_top=0,
        max_candidates=0,
        workers=1,
        proxy_config=EvalConfig(fidelity="proxy", **tiny),
        full_config=EvalConfig(fidelity="full", **tiny),
        go_proxy_config=go_proxy,
        go_full_config=go_full,
    )
    run_search(d1, cfg1)
    store = RunStore(d1)
    rec = store.top(1, fidelity="proxy")[0]
    assert rec is not None and rec["config"]["rounds"] == 3
    assert rec["program_hash"] == program_hash(rec["program"])
    store.close()

    d2 = str(tmp_path / "explore")
    cfg2 = SearchConfig(
        budget_seconds=60,
        seed=1,
        builtins=["tic_tac_toe"],
        seed_full_top=1,
        max_candidates=24,
        promote_threshold=0.0,
        promote_batch=2,
        min_full_seconds=0.0,
        initial_full_estimate=0.2,
        workers=1,
        proxy_config=EvalConfig(fidelity="proxy", **tiny),
        full_config=EvalConfig(fidelity="full", **tiny),
    )
    res = run_search(d2, cfg2)
    assert res["total_proxy"] >= 20
    store = RunStore(d2)
    fams = set()
    for r in store.records(fidelity="proxy", valid_only=True):
        fams.add(_family(r["program"]))
    store.close()
    assert {"classic", "go", "pieces"}.issubset(fams)
