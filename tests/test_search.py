import os

import torch

from autogamer.cli import main
from autogamer.eval.evaluate import EvalConfig
from autogamer.search import Archive, RunStore, SearchConfig, parse_budget, run_search
from autogamer.search.archive import Archive, archive_key, descriptor, pareto_front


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
    rec1 = {"ruleset": {"width": 3, "height": 3, "win_type": "line", "k": 3, "mode": "place"}}
    rec2 = {"ruleset": {"width": 3, "height": 3, "win_type": "line", "k": 3, "mode": "place"}}
    assert descriptor(rec1) == descriptor(rec2)
    rec3 = {"ruleset": {"width": 3, "height": 3, "win_type": "line", "k": 3, "mode": "place", "capture": "flip"}}
    assert descriptor(rec1) != descriptor(rec3)


def test_archive_keeps_best_per_bin():
    arch = Archive()
    base = {"valid": True, "ruleset": {"width": 3, "height": 3, "win_type": "line", "k": 3, "mode": "place"}}
    a = dict(base, score=0.4, ruleset_hash="a")
    b = dict(base, score=0.6, ruleset_hash="b")
    c = dict(base, score=0.5, ruleset_hash="c")
    assert arch.add(a)
    assert arch.add(b)
    assert not arch.add(c)
    assert [r["ruleset_hash"] for r in arch.entries()] == ["b"]


def test_descriptor_behavior_buckets_and_archive_keeps_all_bins():
    rs = {"width": 4, "height": 4, "win_type": "line", "k": 3, "mode": "place"}
    short = {
        "valid": True, "ruleset": rs, "score": 0.5, "ruleset_hash": "s",
        "descriptors": {"strong_mean_length": 5.0},
        "criteria": {"balance": {"draw_rate": 0.0}},
    }
    long_high = {
        "valid": True, "ruleset": rs, "score": 0.55, "ruleset_hash": "l",
        "descriptors": {"strong_mean_length": 20.0},
        "criteria": {"balance": {"draw_rate": 0.8}},
    }
    assert descriptor(short) != descriptor(long_high)
    assert descriptor(short).endswith("|short|lowdraw")
    assert descriptor(long_high).endswith("|long|highdraw")
    arch = Archive(top_n=2)
    assert arch.add(short)
    assert arch.add(long_high)
    # a third distinct behavioral bin beyond top_n is still kept for parent sampling
    third = {
        "valid": True,
        "ruleset": {"width": 4, "height": 4, "win_type": "line", "k": 3, "mode": "place", "capture": "flip"},
        "score": 0.2, "ruleset_hash": "t",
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
    base = {"valid": True, "ruleset": {"width": 4, "height": 4, "win_type": "line", "k": 3, "mode": "place"}}
    a = dict(base, ruleset_hash="a", score=0.6, criteria=crit(0.9, 0.3, 0.5, 0.5, 0.5, 0.5), descriptors={})
    b = dict(
        base,
        ruleset_hash="b",
        score=0.55,
        criteria=crit(0.2, 0.8, 0.5, 0.5, 0.5, 0.5),
        descriptors={},
        ruleset={**base["ruleset"], "capture": "flip"},
    )
    c = dict(base, ruleset_hash="c", score=0.4, criteria=crit(0.1, 0.2, 0.2, 0.2, 0.2, 0.2), descriptors={})
    front = pareto_front([a, b, c])
    assert {r["ruleset_hash"] for r in front} == {"a", "b"}
    arch = Archive(top_n=1)
    assert arch.add(c)
    assert arch.add(a)
    assert arch.add(b)
    assert {r["ruleset_hash"] for r in arch.front_entries()} == {"a", "b"}

    live = dict(a, descriptors={"rule_usage": {"dead": []}})
    dead = dict(a, ruleset_hash="d", descriptors={"rule_usage": {"dead": ["movement"]}})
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
    lineages = [store.lineage(r["ruleset_hash"]) for r in full]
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
        best = store.record_for(r["ruleset_hash"])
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
    lineages = [store.lineage(r["ruleset_hash"]) for r in store.records(fidelity="full")]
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


def test_propose_mutation_named_reports_operators():
    import numpy as np

    from autogamer.rules import BUILTINS, propose_mutation_named

    rng = np.random.default_rng(4)
    out = propose_mutation_named(BUILTINS["three_in_row_4x4"], rng)
    assert out is not None
    cand, ops = out
    assert ops and all(isinstance(o, str) for o in ops)
    assert cand is not None


def test_cli_show_and_replay(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    run_search(run_dir, _tiny_search(max_candidates=1))
    store = RunStore(run_dir)
    top = store.top(1, fidelity="full")
    assert top
    h = top[0]["ruleset_hash"]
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
