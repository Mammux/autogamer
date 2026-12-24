from collections import Counter

import numpy as np
import pytest
import torch

from autogamer.engine import compile_rules, initial_state, legal_actions, position_key, step
from autogamer.engine.game import DRAW, ONGOING, State
from autogamer.eval.evaluate import EvalConfig
from autogamer.rules import (
    BUILTINS,
    MovePattern,
    PieceDef,
    Ruleset,
    normalize,
    propose_mutation,
    random_ruleset,
    ruleset_hash,
    structural_errors,
)
from autogamer.search import RunStore, SearchConfig, run_search


def _family(rs):
    if rs.mode == "go":
        return "go"
    if rs.mode == "pieces" or rs.pieces:
        return "pieces"
    return "classic"


def _is_asym_classic(rs):
    return rs.mode not in ("go", "pieces") and rs.p0_rules is not None and rs.p1_rules is not None


def test_mutations_reach_all_families_and_features():
    rng = np.random.default_rng(11)
    classic = BUILTINS["tic_tac_toe"]
    go = BUILTINS["mini_go_7x7"]
    chess = BUILTINS["simple_chess"]

    # classic seed reaches Go and piece families, plus classic variants
    c = Counter()
    go_objs, piece_objs = set(), set()
    for _ in range(600):
        cand = propose_mutation(classic, rng)
        if cand is None:
            continue
        assert structural_errors(cand) == []
        fam = _family(cand)
        c[fam] += 1
        if fam == "go":
            go_objs.add((cand.win_type, cand.ko_rule))
        elif fam == "pieces":
            piece_objs.add(cand.win_type)
    assert c["classic"] > 50 and c["go"] > 0 and c["pieces"] > 0

    # Go seed mutates Go parameters/objectives and can convert to other families
    cg = Counter()
    komis, kos, go_wins, suicides, passes = set(), set(), set(), set(), set()
    for _ in range(400):
        cand = propose_mutation(go, rng)
        if cand is None:
            continue
        assert structural_errors(cand) == []
        fam = _family(cand)
        cg[fam] += 1
        if fam == "go":
            komis.add(cand.komi)
            kos.add(cand.ko_rule)
            go_wins.add(cand.win_type)
            suicides.add(cand.allow_suicide)
            passes.add(cand.passes_to_end)
    assert cg["go"] > 50 and cg["pieces"] > 0 and cg["classic"] > 0
    assert len(komis) > 1 and len(kos) > 1 and len(go_wins) > 1
    assert len(suicides) == 2 and len(passes) > 1

    # Chess seed mutates piece sets/layouts/objectives and can convert to other families
    cc = Counter()
    piece_wins, piece_ids, relative_seen, royal_flags = set(), set(), False, set()
    for _ in range(400):
        cand = propose_mutation(chess, rng)
        if cand is None:
            continue
        assert structural_errors(cand) == []
        fam = _family(cand)
        cc[fam] += 1
        if fam == "pieces":
            piece_wins.add(cand.win_type)
            piece_ids.add(tuple(p.id for p in cand.pieces))
            for p in cand.pieces:
                for m in p.moves:
                    relative_seen = relative_seen or m.relative
                royal_flags.add(p.royal)
    assert cc["pieces"] > 50 and cc["go"] > 0 and cc["classic"] > 0
    assert len(piece_wins) >= 2 and len(piece_ids) > 3
    assert relative_seen and len(royal_flags) >= 2


def test_random_ruleset_covers_families_and_objectives():
    rng = np.random.default_rng(5)
    fams = Counter()
    go_wins, piece_wins, ko_rules, komis = set(), set(), set(), set()
    asym_classic = 0
    for _ in range(180):
        rs = random_ruleset(rng)
        assert structural_errors(rs) == []
        fam = _family(rs)
        fams[fam] += 1
        if fam == "go":
            go_wins.add(rs.win_type)
            ko_rules.add(rs.ko_rule)
            komis.add(rs.komi)
        elif fam == "pieces":
            piece_wins.add(rs.win_type)
        elif _is_asym_classic(rs):
            asym_classic += 1
    assert fams["classic"] > 0 and fams["go"] > 0 and fams["pieces"] > 0
    assert len(go_wins) >= 2 and len(piece_wins) >= 2
    assert len(ko_rules) >= 1 and len(komis) >= 1
    assert asym_classic > 0


def test_mutated_rulesets_compile_and_play():
    rng = np.random.default_rng(21)
    seeds = [BUILTINS["tic_tac_toe"], BUILTINS["mini_go_7x7"], BUILTINS["simple_chess"]]
    checked = 0
    for seed in seeds:
        found = 0
        for _ in range(120):
            cand = propose_mutation(seed, rng)
            if cand is None or structural_errors(cand):
                continue
            c = compile_rules(cand)
            st = initial_state(c)
            for _ in range(3):
                if st.result != ONGOING:
                    break
                acts = legal_actions(c, st)
                assert acts or st.result != ONGOING
                if not acts:
                    break
                st = step(c, st, acts[int(rng.integers(len(acts)))])
            assert st.result != ONGOING or st.ply <= 3
            found += 1
            checked += 1
            if found >= 6:
                break
        assert found > 0, seed
    assert checked >= 18


def test_piece_and_go_combined_objectives():
    # piece mode with a line objective: win by forming a line with moving pieces
    rs_line = normalize(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="line",
            k=3,
            directions=("h",),
            max_turns=32,
            repetition_limit=None,
            pieces=(
                PieceDef("K", (MovePattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=True),
                PieceDef(
                    "Q",
                    (MovePattern(rays=((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))),),
                ),
            ),
            initial_pieces=((0, 0, "K"), (0, 1, "Q"), (0, 6, "Q"), (1, 15, "K")),
        )
    )
    c = compile_rules(rs_line)
    st = initial_state(c)
    move = c.n + 6 * c.n + 2
    assert move in legal_actions(c, st)
    assert step(c, st, move).result == 0

    # piece majority objective resolves at the move limit
    rs_maj = normalize(
        Ruleset(
            width=4,
            height=4,
            mode="pieces",
            win_type="majority",
            max_turns=4,
            repetition_limit=None,
            pieces=(PieceDef("K", (MovePattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=False),),
            initial_pieces=((0, 0, "K"), (0, 1, "K"), (1, 15, "K")),
        )
    )
    c2 = compile_rules(rs_maj)
    p0 = (1 << 0) | (1 << 1)
    p1 = 1 << 15
    pieces0 = (p0,)
    pieces1 = (p1,)
    st2 = State(p0, p1, 0, 0, (), ONGOING, pieces0, pieces1)
    # move a P0 piece without capturing; reaching ply 4 resolves 2 vs 1
    for _ in range(4):
        if st2.result != ONGOING:
            break
        acts = legal_actions(c2, st2)
        # pick a move that keeps the P1 piece alive
        chosen = None
        for a in acts:
            ns = step(c2, st2, a)
            if ns.p1 != 0:
                chosen = a
                break
        assert chosen is not None
        st2 = step(c2, st2, chosen)
    assert st2.ply == 4 and st2.result == 0

    # Go mode with a line objective wins immediately on placing a line
    rg = normalize(
        Ruleset(width=3, height=3, mode="go", win_type="line", k=3, directions=("h",), komi=0.0, max_turns=18)
    )
    cg = compile_rules(rg)
    stg = State((1 << 0) | (1 << 1), 0, 0, 2, (position_key(cg, 3, 0, 0),), ONGOING)
    assert 2 in legal_actions(cg, stg)
    assert step(cg, stg, 2).result == 0

    # Go majority resolves by stone count after two passes
    rgm = normalize(
        Ruleset(width=3, height=3, mode="go", win_type="majority", komi=0.0, max_turns=18)
    )
    cgm = compile_rules(rgm)
    st = State(1 << 0, 0, 0, 0, (position_key(cgm, 1, 0, 0),), ONGOING)
    st = step(cgm, st, cgm.pass_action)
    st = step(cgm, st, cgm.pass_action)
    assert st.result == 0

    # Go line objective falls back to area scoring if passes end without a line
    rgf = normalize(
        Ruleset(width=3, height=3, mode="go", win_type="line", k=3, directions=("h",), komi=0.5, max_turns=18)
    )
    cgf = compile_rules(rgf)
    st = State(1 << 0, 1 << 2, 0, 0, (position_key(cgf, 1, 4, 0),), ONGOING)
    st = step(cgf, st, cgf.pass_action)
    st = step(cgf, st, cgf.pass_action)
    assert st.result == 1  # 1 vs 1 + 0.5 komi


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
    # explicitly seed only a Go builtin and confirm the Go profile config was used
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
    assert rec["program_hash"] == rec["ruleset_hash"]
    store.close()

    # a mutation search seeded from tic_tac_toe reaches Go and piece families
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
        mode = r["program"]["setup"].get("mode")
        fams.add("go" if mode == "go" else "pieces" if mode == "pieces" else "classic")
    store.close()
    assert {"classic", "go", "pieces"}.issubset(fams)
