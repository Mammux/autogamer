import os

import torch

from autogamer.cli import main
from autogamer.eval.evaluate import EvalConfig
from autogamer.search import Archive, RunStore, SearchConfig, parse_budget, run_search
from autogamer.search.archive import (
    Archive,
    archive_key,
    behavior_vector,
    descriptor,
    novelty_distance,
    pareto_front,
)
from autogamer.rules import build_program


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


def test_parse_budget():
    assert parse_budget("90s") == 90
    assert parse_budget("2m") == 120
    assert parse_budget("1.5h") == 5400
    assert parse_budget(30) == 30


def test_descriptor_bins():
    p1 = build_program(width=3, height=3, k=3, mode="place")
    p2 = build_program(width=3, height=3, k=3, mode="place")
    assert descriptor({"program": p1}) == descriptor({"program": p2})
    p3 = build_program(width=3, height=3, k=3, mode="place", capture="flip")
    assert descriptor({"program": p1}) != descriptor({"program": p3})


def test_archive_keeps_best_per_bin():
    arch = Archive()
    prog = build_program(width=3, height=3, k=3, mode="place")
    base = {"valid": True, "program": prog}
    a = dict(base, score=0.4, program_hash="a")
    b = dict(base, score=0.6, program_hash="b")
    c = dict(base, score=0.5, program_hash="c")
    assert arch.add(a)
    assert arch.add(b)
    assert not arch.add(c)
    assert [r["program_hash"] for r in arch.entries()] == ["b"]
    assert arch.remove("b")
    assert arch.entries() == [] and arch.top == [] and arch.front == []
    # re-adding after eviction works
    assert arch.add(c)
    assert [r["program_hash"] for r in arch.entries()] == ["c"]


def test_descriptor_behavior_buckets_and_archive_keeps_all_bins():
    prog = build_program(width=4, height=4, k=3, mode="place")
    short = {
        "valid": True, "program": prog, "score": 0.5, "program_hash": "s",
        "descriptors": {"strong_mean_length": 5.0},
        "criteria": {"balance": {"draw_rate": 0.0}},
    }
    long_high = {
        "valid": True, "program": prog, "score": 0.55, "program_hash": "l",
        "descriptors": {"strong_mean_length": 20.0},
        "criteria": {"balance": {"draw_rate": 0.8}},
    }
    assert descriptor(short) != descriptor(long_high)
    assert descriptor(short).endswith("|short|lowdraw")
    assert descriptor(long_high).endswith("|long|highdraw")
    arch = Archive(top_n=2)
    assert arch.add(short)
    assert arch.add(long_high)
    third = {
        "valid": True,
        "program": build_program(width=4, height=4, k=3, mode="place", capture="flip"),
        "score": 0.2, "program_hash": "t",
        "descriptors": {"strong_mean_length": 10.0},
        "criteria": {"balance": {"draw_rate": 0.2}},
    }
    assert arch.add(third)
    assert len(arch.entries()) == 3
    assert len(arch.top) == 2


def test_pareto_front_and_behavioral_archive_key():
    crit = lambda d, s, b, de, t, di: {
        "depth": {"score": d},
        "skill": {"score": s},
        "balance": {"score": b},
        "decisiveness": {"score": de},
        "tension": {"score": t},
        "diversity": {"score": di},
    }
    base = {"valid": True, "program": build_program(width=4, height=4, k=3, mode="place")}
    a = dict(base, program_hash="a", score=0.6, criteria=crit(0.9, 0.3, 0.5, 0.5, 0.5, 0.5), descriptors={})
    b = dict(
        base,
        program_hash="b",
        score=0.55,
        criteria=crit(0.2, 0.8, 0.5, 0.5, 0.5, 0.5),
        descriptors={},
        program=build_program(width=4, height=4, k=3, mode="place", capture="flip"),
    )
    c = dict(base, program_hash="c", score=0.4, criteria=crit(0.1, 0.2, 0.2, 0.2, 0.2, 0.2), descriptors={})
    front = pareto_front([a, b, c])
    assert {r["program_hash"] for r in front} == {"a", "b"}
    arch = Archive(top_n=1)
    assert arch.add(c)
    assert arch.add(a)
    assert arch.add(b)
    assert {r["program_hash"] for r in arch.front_entries()} == {"a", "b"}

    live = dict(a, descriptors={"rule_usage": {"dead": []}})
    dead = dict(a, program_hash="d", descriptors={"rule_usage": {"dead": ["movement"]}})
    assert archive_key(live) != archive_key(dead)


def test_search_with_full_exploration(tmp_path):
    run_dir = str(tmp_path / "explore")
    res = run_search(run_dir, _tiny_search(max_candidates=2, exploration_prob=1.0))
    assert res["total_proxy"] >= 3
    assert res["archive_bins"] >= 1


def test_search_creates_archive_lineage_and_resumes(tmp_path):
    run_dir = str(tmp_path / "run")
    res = run_search(run_dir, _tiny_search())
    assert res["total_proxy"] >= 3  # seed + mutated candidates
    assert res["total_full"] >= 2
    assert res["archive_bins"] >= 1
    store = RunStore(run_dir)
    full = store.records(fidelity="full", valid_only=True)
    assert len(full) >= 2
    # at least one mutated candidate has lineage pointing to an evaluated parent
    lineages = [store.lineage(r["program_hash"]) for r in full]
    assert any(lin and lin["parent_hash"] for lin in lineages)
    assert any(
        lin and lin["mutation"].get("type") == "mutate" and lin["mutation"].get("changed")
        for lin in lineages
    )
    # lineage parent is a known evaluated hash
    known = store.known_hashes()
    for lin in lineages:
        if lin and lin["parent_hash"]:
            assert lin["parent_hash"] in known
    # record_for prefers the full record when both fidelities exist for a hash
    for r in full:
        best = store.record_for(r["program_hash"])
        assert best is not None and best.get("fidelity") == "full"
    # resume: cached seed is not re-evaluated and one more candidate is added
    before_proxy = store.count("proxy")
    before_full = store.count("full")
    store.close()
    res2 = run_search(run_dir, _tiny_search(max_candidates=1, budget_seconds=60))
    assert res2["new_evaluations"]["proxy"] == 1
    store2 = RunStore(run_dir)
    # seed proxy and full were cached
    assert store2.count("proxy") == before_proxy + 1
    assert store2.count("full") >= before_full
    store2.close()


def test_search_local_refinement_and_operator_weights(tmp_path):
    run_dir = str(tmp_path / "refine")
    res = run_search(
        run_dir,
        _tiny_search(max_candidates=3, refine_prob=1.0, exploration_prob=0.0),
    )
    assert res["pareto_front"] >= 1
    store = RunStore(run_dir)
    lineages = [store.lineage(r["program_hash"]) for r in store.records(fidelity="full")]
    lineages = [lin for lin in lineages if lin]
    assert any(
        lin["mutation"].get("type") == "refine" and lin["mutation"].get("ops")
        for lin in lineages
    )
    assert any(
        lin["parent_hash"] for lin in lineages if lin["mutation"].get("type") == "refine"
    )
    store.close()
    assert isinstance(res["operator_weights"], dict)


def test_search_bandit_operator_stats_and_audit(tmp_path):
    from autogamer.audit import audit_run, format_audit

    run_dir = str(tmp_path / "bandit")
    res = run_search(
        run_dir,
        _tiny_search(
            max_candidates=6,
            exploration_prob=0.0,
            operator_allocation="bandit",
            confirm_in_loop=False,
        ),
    )
    store = RunStore(run_dir)
    stats = store.get_meta("operator_stats")
    weights = store.get_meta("operator_weights")
    config = store.get_meta("search_config") or {}
    store.close()
    assert config.get("operator_allocation") == "bandit"
    assert stats and any(int(st.get("attempts", 0)) > 0 for st in stats.values())
    assert any(int(st.get("full", 0)) > 0 for st in stats.values())
    for st in stats.values():
        assert set(
            {
                "attempts", "valid", "full", "full_valid", "full_good",
                "confirmed", "confirmed_valid", "confirmed_good",
                "successes", "failures",
            }
        ).issubset(st)
    assert weights and all(0.0 < float(v) < 1.0 for v in weights.values())
    assert res["operator_stats"]
    report = audit_run(run_dir)
    bandit = report["run"]["operator_bandit_stats"]
    assert report["run"]["operator_allocation"] == "bandit"
    assert bandit and any(st["attempts"] > 0 for st in bandit.values())
    for st in bandit.values():
        assert {
            "valid_rate", "full_yield", "confirmed_yield", "uncertainty"
        }.issubset(st)
        assert 0.0 <= st["uncertainty"] <= 0.5
    text = format_audit(report)
    assert "Operator bandit stats" in text


def test_search_multiplicative_operator_allocation_still_supported(tmp_path):
    run_dir = str(tmp_path / "multiplicative")
    res = run_search(
        run_dir,
        _tiny_search(
            max_candidates=3,
            exploration_prob=0.0,
            operator_allocation="multiplicative",
        ),
    )
    assert isinstance(res["operator_weights"], dict)
    store = RunStore(run_dir)
    assert store.get_meta("operator_stats", {}) == {}
    store.close()


def test_propose_mutation_named_reports_operators():
    import numpy as np

    from autogamer.rules import BUILTINS
    from autogamer.rules.search_mutate import propose_program_mutation

    rng = np.random.default_rng(4)
    out = propose_program_mutation(BUILTINS["three_in_row_4x4"], rng)
    assert out is not None
    cand, ops = out
    assert ops and all(isinstance(o, str) for o in ops)
    assert cand is not None and cand.get("schema") == "autogamer.rule-ir"


def test_cli_show_and_replay(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    run_search(run_dir, _tiny_search(max_candidates=1))
    store = RunStore(run_dir)
    top = store.top(1, fidelity="full")
    assert top
    h = top[0]["program_hash"]
    store.close()

    rc = main(["show", run_dir, "--top", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "score" in out and h in out

    rc = main(["show", run_dir, "--hash", h])
    out = capsys.readouterr().out
    assert rc == 0
    assert "criteria:" in out

    rc = main(["replay", run_dir, h])
    out = capsys.readouterr().out
    assert rc == 0
    assert ("sample game" in out) or ("no saved sample games" in out)


def test_behavior_novelty_and_rich_archive_keys():
    import numpy as np

    p1 = build_program(width=3, height=3, k=3, mode="place", max_turns=18)
    p2 = build_program(width=4, height=4, k=3, mode="place", capture="flip", max_turns=32)
    base_desc = {
        "strong_mean_length": 10.0,
        "rule_usage": {"dead": [], "exercised_counts": {"capture": 0}},
        "complexity": {"score": 2, "label": "simple"},
    }
    r1 = {
        "program": p1,
        "program_hash": "n1",
        "valid": True,
        "score": 0.5,
        "criteria": {},
        "descriptors": {
            **base_desc,
            "behavior": {
                "games": 4,
                "length": {"mean": 10.0, "std": 1.0},
                "outcomes": {"draw_rate": 0.0, "p0_win_rate": 0.5, "p1_win_rate": 0.5},
                "branching": {"mean": 4.0},
                "action_mix": {"place": 1.0, "move": 0.0, "swap": 0.0, "pass": 0.0},
                "capture_rate": 0.0,
                "state": {"unique_state_ratio": 1.0, "opening_diversity": 0.8},
                "tension": {"lead_changes": 0.5, "comeback_rate": 0.05},
                "rules": {"live_fraction": 1.0, "exercised_fraction": 1.0, "trigger_fire_rate": 1.0, "complexity_score": 2},
                "mechanic_events": {"promotion": 0.0, "goal": 0.0},
            },
            "search_verification": {
                "skill": {"band_score": 0.5},
                "lift": {"search_win_rate": 0.55},
                "decision_change_rate": 0.2,
                "opening": {"mcts_entropy": 0.7},
            },
        },
    }
    r2 = {
        "program": p2,
        "program_hash": "n2",
        "valid": True,
        "score": 0.5,
        "criteria": {},
        "descriptors": {
            **base_desc,
            "behavior": {
                "games": 4,
                "length": {"mean": 25.0, "std": 5.0},
                "outcomes": {"draw_rate": 0.5, "p0_win_rate": 0.25, "p1_win_rate": 0.25},
                "branching": {"mean": 12.0},
                "action_mix": {"place": 0.4, "move": 0.6, "swap": 0.0, "pass": 0.0},
                "capture_rate": 0.8,
                "state": {"unique_state_ratio": 0.7, "opening_diversity": 0.3},
                "tension": {"lead_changes": 2.0, "comeback_rate": 0.3},
                "rules": {"live_fraction": 0.7, "exercised_fraction": 0.8, "trigger_fire_rate": 0.5, "complexity_score": 6},
                "mechanic_events": {"promotion": 0.5, "goal": 0.0},
            },
            "search_verification": {
                "skill": {"band_score": 0.9},
                "lift": {"search_win_rate": 0.8},
                "decision_change_rate": 0.5,
                "opening": {"mcts_entropy": 0.9},
            },
        },
    }
    v1, v2 = behavior_vector(r1), behavior_vector(r2)
    assert len(v1) == len(v2)
    assert novelty_distance(v1, v1) == 0.0
    assert novelty_distance(v1, v2) > 0.05
    assert archive_key(r1) != archive_key(r2)
    arch = Archive(history=[r1])
    assert arch.novelty(r1) == 1.0
    assert 0.0 < arch.novelty(r2) <= 1.0
    before = arch.novelty(r2)
    arch.observe(r2)
    assert abs(arch.novelty(r2) - before) < 1e-9
    assert len(arch._vectors) == 2


def test_program_recombination_same_and_cross_family():
    import numpy as np

    from autogamer.rules.search_mutate import propose_program_recombination
    from autogamer.rules.program_validate import structural_program_errors
    from autogamer.rules import BUILTINS

    a = build_program(width=3, height=3, win_type="line", k=3, mode="place", max_turns=18)
    b = build_program(width=3, height=3, win_type="group", k=3, mode="place", max_turns=27)
    cand = None
    for seed in range(8):
        cand = propose_program_recombination(a, b, np.random.default_rng(seed))
        if cand is not None:
            break
    assert cand is not None
    assert structural_program_errors(cand) == []
    assert cand["schema"] == "autogamer.rule-ir"
    assert propose_program_recombination(
        a, BUILTINS["simple_chess"], np.random.default_rng(0)
    ) is None


def test_islands_partition_migrate_and_resume(tmp_path):
    import time

    run_dir = str(tmp_path / "islands")
    cfg = _tiny_search(
        islands=2,
        migration_interval_s=0.0,
        migration_count=1,
        max_candidates=4,
    )
    res = run_search(run_dir, cfg)
    assert len(res["islands"]) == 2
    assert sum(1 for isl in res["islands"] if isl["proxy"] > 0) == 2
    assert res["migrations"] >= 1
    store = RunStore(run_dir)
    assert store.get_meta("island_migrations")
    tagged = [
        r for r in store.records(valid_only=True)
        if (store.lineage(r["program_hash"]) or {}).get("mutation", {}).get("island") is not None
    ]
    assert tagged
    store.close()

    cfg2 = _tiny_search(
        islands=2,
        migration_interval_s=0.0,
        migration_count=1,
        max_candidates=1,
    )
    res2 = run_search(run_dir, cfg2)
    assert len(res2["islands"]) == 2
    assert res2["archive_bins"] >= 1
