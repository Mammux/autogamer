import json

from autogamer.engine import compile_rules
from autogamer.eval.diagnostics import (
    analyze_utilization,
    declared_mechanisms,
    tension_details,
    trajectory_metrics,
)
from autogamer.eval.evaluate import EvalConfig, evaluate_ruleset
from autogamer.rules import BUILTINS, Ruleset, normalize


def test_declared_mechanisms_by_family():
    assert declared_mechanisms(compile_rules(BUILTINS["tic_tac_toe"])) == ["placement"]
    assert set(declared_mechanisms(compile_rules(BUILTINS["simple_chess"]))) == {
        "movement",
        "capture",
    }
    assert declared_mechanisms(compile_rules(BUILTINS["mini_go_7x7"])) == [
        "placement",
        "capture",
    ]


def test_utilization_no_dead_modules_for_tic_tac_toe():
    usage = analyze_utilization(
        compile_rules(BUILTINS["tic_tac_toe"]), random_playouts=6, seed=0
    )
    assert usage["dead"] == []
    assert usage["utilization"] == 1.0
    assert usage["multiplier"] == 1.0
    assert usage["exercised"]["placement"] is True


def test_utilization_detects_dead_movement_in_place_then_move():
    # On a full 3x3 board with no captures, movement can never be played:
    # placement is available until the board is full, and by then there is no
    # empty destination for a step move.  This mirrors the dead-rule failure.
    rs = normalize(
        Ruleset(
            width=3,
            height=3,
            win_type="line",
            k=3,
            mode="place_then_move",
            placement="any",
            movement="step",
            max_turns=18,
        )
    )
    compiled = compile_rules(rs)
    usage = analyze_utilization(compiled, random_playouts=8, seed=0)
    assert "movement" in usage["declared"]
    assert "movement" in usage["dead"]
    assert usage["reachable"]["movement"] is False
    assert usage["multiplier"] <= 0.5
    assert usage["utilization"] < 1.0


def test_trajectory_metrics_and_tension_details():
    compiled = compile_rules(BUILTINS["tic_tac_toe"])
    # two sample games: central opening vs corner opening
    games = [[4, 0, 2, 6, 5, 1], [0, 4, 8]]
    metrics = trajectory_metrics(compiled, games)
    assert metrics["games"] == 2
    assert metrics["opening_diversity"] == 1.0
    assert 0.0 < metrics["unique_state_ratio"] <= 1.0

    traces = [[0.0, 0.3, -0.2, 0.4, 0.6], [0.8, 0.9, 0.95, 0.99]]
    details = tension_details(traces, [0, 1])
    assert details["games"] == 2
    assert details["comeback_rate"] >= 0.0
    assert details["early_decided_rate"] == 0.5


def test_evaluation_penalizes_dead_mechanics():
    rs = normalize(
        Ruleset(
            width=3,
            height=3,
            win_type="line",
            k=3,
            mode="place_then_move",
            placement="any",
            movement="step",
            max_turns=18,
        )
    )
    cfg = EvalConfig(
        fidelity="test",
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        playouts=4,
        use_solver=False,
        train_overrides={"games_per_round": 16, "updates_per_round": 2},
    )
    rec = evaluate_ruleset(rs, cfg, save_games=True)
    assert rec["valid"] is True
    assert "movement" in rec["descriptors"]["rule_usage"]["dead"]
    assert "movement" not in rec["descriptors"]["live_modules"]
    assert rec["utilization_multiplier"] <= 0.5
    assert rec["score"] <= rec["score_before_utilization"] + 1e-9
    assert "robust" in rec["criteria"]["depth"]
    assert "ci95" in rec["criteria"]["skill"]
    json.dumps(rec)
