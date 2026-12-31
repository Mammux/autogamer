import json

import torch

from autogamer.engine import compile_rules
from autogamer.eval.evaluate import (
    EvalConfig,
    band_score,
    evaluate_program,
    _gap_pairs,
    _tension_from_traces,
)
from autogamer.eval.ratings import fit_elo
from autogamer.eval.solver import solve
from autogamer.rules import BUILTINS, build_program


def test_band_score():
    assert band_score(0.8) == 1.0
    assert band_score(0.7) == 1.0
    assert band_score(0.9) == 1.0
    assert band_score(0.4) < 1e-9
    assert band_score(1.0) < band_score(0.95) < 1.0
    assert 0 < band_score(0.65) < 1.0
    assert band_score(0.9) > band_score(0.98)


def test_gap_pairs():
    pairs = _gap_pairs(16)
    assert all(hi < 16 and lo >= 1 and hi > lo for hi, lo in pairs)
    assert len(pairs) >= 1
    assert pairs[0] == (8, 4)


def test_tension_traces():
    score, n = _tension_from_traces([[0.0, 0.1, -0.1, 0.2, 0.1], [0.8, 0.9, 0.95, 0.9]])
    assert n == 2
    assert 0.0 <= score <= 1.0
    # the second game is decided early, so it should score lower tension
    only_swing, _ = _tension_from_traces([[0.0, 0.2, -0.2, 0.3]])
    only_blowout, _ = _tension_from_traces([[0.8, 0.9, 0.95, 0.99]])
    assert only_swing > only_blowout


def test_elo_ranking_and_draws():
    matches = [
        {"a": "strong", "b": "random", "wins_a": 40, "wins_b": 5, "draws": 5},
        {"a": "mid", "b": "random", "wins_a": 25, "wins_b": 15, "draws": 10},
        {"a": "strong", "b": "mid", "wins_a": 25, "wins_b": 15, "draws": 0},
    ]
    r = fit_elo(matches)
    assert r["random"] == 0.0
    assert r["strong"] > r["mid"] > r["random"]
    # pure win/loss mirror match should be equal ratings
    r2 = fit_elo(
        [
            {"a": "a", "b": "b", "wins_a": 10, "wins_b": 10, "draws": 0},
        ]
    )
    assert abs(r2["a"] - r2["b"]) < 1e-6


def test_solver_tic_tac_toe_and_forced_win():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    res = solve(c, max_states=20000)
    assert res.solved and res.value == 0
    assert res.optimal_actions is not None and len(res.optimal_actions) == 9
    rs = build_program(width=3, height=3, win_type="majority", mode="place", max_turns=18)
    res2 = solve(compile_rules(rs))
    assert res2.solved and res2.value == 1


def test_solver_respects_cap():
    c = compile_rules(BUILTINS["five_in_row_6x6"])
    res = solve(c, max_states=200)
    assert not res.solved
    assert "cap" in (res.reason or "")


def test_evaluate_record_structure_and_artifacts(tmp_path):
    cfg = EvalConfig(
        fidelity="test",
        rounds=4,
        seeds=1,
        games_anchor=8,
        games_ladder=8,
        games_gap=8,
        games_strong=8,
        playouts=6,
        solver_max_states=10000,
        train_overrides={"games_per_round": 24, "updates_per_round": 4, "lr": 1e-3},
    )
    rec = evaluate_program(
        BUILTINS["tic_tac_toe"], cfg, save_games=True, model_dir=str(tmp_path)
    )
    assert rec["valid"] is True
    assert rec["program_hash"] and rec["program"]["board"]["width"] == 3
    assert "ruleset" not in rec
    assert 0.0 <= rec["score"] <= 1.0
    assert set(rec["criteria"]) == {
        "depth",
        "skill",
        "balance",
        "decisiveness",
        "tension",
        "diversity",
    }
    assert len(rec["criteria"]["depth"]["curves"][0]) == 4
    assert len(rec["sample_games"]) >= 1
    assert list(tmp_path.glob("*.pt"))
    json.dumps(rec)  # must be JSON serializable
    assert rec["descriptors"]["solver"]["solved"] is True


def test_evaluate_asymmetric_ruleset():
    cfg = EvalConfig(
        fidelity="test",
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        playouts=6,
        use_solver=False,
        train_overrides={"games_per_round": 24, "updates_per_round": 3},
    )
    rec = evaluate_program(BUILTINS["directional_lines_5x5"], cfg)
    assert rec["valid"] is True
    assert rec["descriptors"]["asymmetric"] is True
    assert rec["program"]["players"][0]["directions"] == ["h"]
    assert rec["program"]["players"][1]["directions"] == ["v"]
    json.dumps(rec)


def test_confidence_lower_bound_and_search_evaluation():
    cfg = EvalConfig(
        fidelity="test",
        rounds=2,
        seeds=2,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        playouts=4,
        use_solver=False,
        search_eval_sims=2,
        search_eval_games=2,
        train_overrides={"games_per_round": 8, "updates_per_round": 2},
    )
    rec = evaluate_program(BUILTINS["tic_tac_toe"], cfg)
    assert rec["valid"] is True
    assert rec["score_confidence"]["lcb_enabled"] is True
    assert rec["score"] == rec["score_confidence"]["lower"]
    assert rec["score_point"] == rec["score_confidence"]["point"]
    assert rec["score"] <= rec["score_point"] + 1e-9
    assert "planning" in rec["criteria"]
    assert rec["descriptors"]["search_verification"]["sims"] == 2
    assert rec["descriptors"]["search_verification"]["games_per_match"] == 2
    for name, lower in rec["criteria_lower"].items():
        assert lower <= rec["criteria"][name].get("score", 1.09) + 1e-9
    assert "score" in rec["criteria"]["skill"]


def test_evaluate_invalid_ruleset():
    rs = build_program(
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
    rec = evaluate_program(rs, EvalConfig(fidelity="test", rounds=2, seeds=1, playouts=4))
    assert rec["valid"] is False
    assert rec["score"] == 0.0
    assert rec["errors"]
