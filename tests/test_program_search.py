import numpy as np

from autogamer.engine import compile_rules, initial_state, step
from autogamer.eval.evaluate import EvalConfig, evaluate_program
from autogamer.rules import BUILTINS
from autogamer.rules.program import canonical_program, program_from_ruleset, program_hash
from autogamer.rules.program_validate import validate_program_playable
from autogamer.rules.search_mutate import (
    canonicalize_program_for_search,
    program_is_valid,
    propose_program_mutation,
)
from autogamer.search import RunStore, SearchConfig, run_search


def _tiny(fidelity):
    return EvalConfig(
        fidelity=fidelity,
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        use_solver=False,
        playouts=4,
        train_overrides={"games_per_round": 16, "updates_per_round": 2},
    )


def _tiny_search(**kw):
    base = dict(
        budget_seconds=60.0,
        seed=1,
        builtins=["tic_tac_toe"],
        seed_full_top=1,
        max_candidates=4,
        promote_threshold=0.0,
        promote_batch=1,
        min_full_seconds=0.0,
        initial_full_estimate=0.2,
        proxy_config=_tiny("proxy"),
        full_config=_tiny("full"),
    )
    base.update(kw)
    return SearchConfig(**base)


def test_program_mutation_paths_are_canonical_and_executable():
    rng = np.random.default_rng(0)
    ttt_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["tic_tac_toe"]))
    saw_expr = False
    for _ in range(120):
        res = propose_program_mutation(ttt_prog, rng, max_complexity_score=12)
        assert res is not None
        prog, ops = res
        assert ops
        assert prog == canonical_program(prog)
        assert program_is_valid(prog)
        assert program_hash(prog) != program_hash(ttt_prog)
        if prog["players"][0]["win_type"] == "expr":
            saw_expr = True
        assert compile_rules(prog) is not None
    assert saw_expr

    # program-native check/royal-safety toggle on a piece program
    chess_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["simple_chess"]))
    found_check = False
    for _ in range(50):
        res = propose_program_mutation(chess_prog, rng, operator_weights={"check_toggle": 1000.0})
        assert res is not None
        prog, ops = res
        if ops == ["check_toggle"]:
            found_check = True
            assert program_is_valid(prog)
            assert prog["setup"]["royal_check"] is True
            assert any(l.get("id") == "royal_safety" for l in prog["legality"])
            break
    assert found_check

    # Go trigger parameter mutation keeps setup and trigger effects in sync
    go_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["mini_go_7x7"]))
    res = None
    for _ in range(30):
        res = propose_program_mutation(go_prog, rng, operator_weights={"go_passes": 1000.0})
        if res is not None and res[1] == ["go_passes"]:
            break
    assert res is not None and res[1] == ["go_passes"]
    prog, _ops = res
    assert program_is_valid(prog)
    setup = prog["setup"]
    pass_trigger = next(t for t in prog["triggers"] if t["id"] == "go_pass")
    assert pass_trigger["effects"][0]["passes_to_end"] == setup["passes_to_end"]

    # direct trigger/effect module mutation: change a capture trigger effect
    flip_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["flip_4x4"]))
    res = None
    for _ in range(30):
        res = propose_program_mutation(flip_prog, rng, operator_weights={"capture_trigger": 1000.0})
        if res is not None and res[1] == ["capture_trigger"]:
            break
    assert res is not None and res[1] == ["capture_trigger"]
    prog, _ops = res
    assert program_is_valid(prog)
    assert compile_rules(prog) is not None


def test_search_uses_program_as_primary_identity_and_record(tmp_path):
    run_dir = str(tmp_path / "run")
    res = run_search(run_dir, _tiny_search(max_candidates=3, refine_prob=0.5))
    assert res["total_proxy"] >= 4 and res["total_full"] >= 2
    store = RunStore(run_dir)
    full = store.records(fidelity="full", valid_only=True)
    proxies = store.records(fidelity="proxy", valid_only=True)
    assert full and proxies
    for rec in full + proxies:
        prog = canonical_program(rec["program"])
        p_hash = program_hash(prog)
        assert rec["program_hash"] == p_hash
        assert rec["ruleset_hash"] == p_hash
        assert "ruleset" not in rec
        assert "legacy_ruleset_hash" not in rec
        assert program_is_valid(prog)
    for rec in full:
        assert rec["descriptors"]["rule_program"]["hash"] == rec["program_hash"]
        lin = store.lineage(rec["program_hash"])
        assert lin is not None
        if lin["parent_hash"]:
            assert lin["parent_hash"] in store.known_hashes()
            assert lin["mutation"].get("ops")
    store.close()


def test_program_evaluation_and_objective_mutation_are_honored():
    rs = BUILTINS["tic_tac_toe"]
    prog = canonicalize_program_for_search(program_from_ruleset(rs))
    cfg = _tiny("test")
    rec = evaluate_program(prog, cfg)
    assert rec["valid"] is True
    assert rec["program_hash"] == program_hash(prog)
    assert rec["ruleset_hash"] == rec["program_hash"]
    assert "ruleset" not in rec
    assert canonical_program(rec["program"]) == prog

    # mutate the program objective directly; the engine consumes the program
    bad = canonical_program(prog)
    bad["objectives"][0]["when"] = {"op": "const", "value": False}
    ok, errs, _stats = validate_program_playable(bad, playouts=4, seed=0)
    assert ok and not errs
    c = compile_rules(bad)
    st = initial_state(c)
    for a in (0, 1, 4, 2, 8):  # X completes the diagonal, but objective was disabled
        st = step(c, st, a)
    assert st.result == -1

    # unsupported trigger conditions are rejected by program validation
    flip_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["flip_4x4"]))
    invalid = canonical_program(flip_prog)
    invalid["triggers"][0]["when"] = {"op": "const", "value": False}
    ok2, errs2, _ = validate_program_playable(invalid, playouts=4, seed=0)
    assert not ok2 and any("unsupported condition" in e for e in errs2)
