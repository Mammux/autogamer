import numpy as np

from autogamer.eval.evaluate import EvalConfig, evaluate_ruleset
from autogamer.rules import BUILTINS, ruleset_hash
from autogamer.rules.program import (
    canonical_program,
    program_from_ruleset,
    program_hash,
    ruleset_from_program,
)
from autogamer.rules.search_mutate import (
    canonicalize_program_for_search,
    program_roundtrips,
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


def test_program_mutation_paths_are_canonical_and_roundtrip():
    rng = np.random.default_rng(0)
    ttt_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["tic_tac_toe"]))
    saw_expr = False
    for _ in range(120):
        res = propose_program_mutation(ttt_prog, rng, max_complexity_score=12)
        assert res is not None
        prog, ops = res
        assert ops
        assert prog == canonical_program(prog)
        assert program_roundtrips(prog)
        assert program_hash(prog) != program_hash(ttt_prog)
        rs = ruleset_from_program(prog)
        if rs.win_type == "expr":
            saw_expr = True
    assert saw_expr

    # program-native check/royal-safety toggle on a piece program
    chess_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["simple_chess"]))
    found_check = False
    for _ in range(50):
        res = propose_program_mutation(
            chess_prog,
            rng,
            operator_weights={"legacy": 0.001, "program_check": 1000.0},
        )
        assert res is not None
        prog, ops = res
        if ops == ["program_check"]:
            found_check = True
            assert program_roundtrips(prog)
            assert ruleset_from_program(prog).royal_check is True
            assert prog["setup"]["royal_check"] is True
            break
    assert found_check

    # program-native Go trigger parameter mutation keeps setup and triggers in sync
    go_prog = canonicalize_program_for_search(program_from_ruleset(BUILTINS["mini_go_7x7"]))
    res = None
    for _ in range(30):
        res = propose_program_mutation(
            go_prog,
            rng,
            operator_weights={"legacy": 0.001, "program_trigger": 1000.0},
        )
        if res is not None and res[1] == ["program_trigger"]:
            break
    assert res is not None and res[1] == ["program_trigger"]
    prog, _ops = res
    assert program_roundtrips(prog)
    rs = ruleset_from_program(prog)
    setup = prog["setup"]
    assert (rs.passes_to_end, rs.ko_rule, rs.allow_suicide) == (
        setup["passes_to_end"],
        setup["ko_rule"],
        setup["allow_suicide"],
    )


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
        assert rec["legacy_ruleset_hash"] == ruleset_hash(ruleset_from_program(prog))
        assert program_roundtrips(prog)
        # legacy hash alias resolves back to the program-identified record
        assert store.record_for(rec["legacy_ruleset_hash"])["program_hash"] == p_hash
        assert store.has(rec["legacy_ruleset_hash"], rec["fidelity"])
    for rec in full:
        assert rec["descriptors"]["rule_program"]["hash"] == rec["program_hash"]
        lin = store.lineage(rec["program_hash"])
        assert lin is not None
        if lin["parent_hash"]:
            assert lin["parent_hash"] in store.known_hashes()
            assert lin["mutation"].get("ops")
    store.close()


def test_evaluate_ruleset_accepts_program_and_rejects_unrepresentable():
    rs = BUILTINS["tic_tac_toe"]
    prog = canonicalize_program_for_search(program_from_ruleset(rs))
    cfg = _tiny("test")
    rec = evaluate_ruleset(rs, cfg, program=prog)
    assert rec["valid"] is True
    assert rec["program_hash"] == program_hash(prog)
    assert rec["ruleset_hash"] == rec["program_hash"]
    assert rec["legacy_ruleset_hash"] == ruleset_hash(rs)
    assert canonical_program(rec["program"]) == prog

    # mutating a module the engine compatibility layer does not encode is rejected
    bad = canonical_program(prog)
    bad["objectives"][0]["when"] = {"op": "const", "value": False}
    bad_rec = evaluate_ruleset(rs, cfg, program=bad)
    assert bad_rec["valid"] is False
    assert any("not representable" in e for e in bad_rec["errors"])
