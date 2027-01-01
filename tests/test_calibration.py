import pytest

from autogamer.eval.calibration import (
    CALIBRATION_VERSION,
    DEFAULT_CRITERIA_WEIGHTS,
    DEFAULT_FAMILY_RELIABILITY,
    DEFAULT_INTERESTING_THRESHOLD,
    DEFAULT_PLANNING_WEIGHT,
    DEFAULT_VERIFIED_GOOD_THRESHOLD,
    calibration_metadata,
    family_reliability_factor,
)
from autogamer.eval.evaluate import EvalConfig, evaluate_program
from autogamer.rules import BUILTINS


def test_calibration_constants_and_metadata():
    assert sum(DEFAULT_CRITERIA_WEIGHTS.values()) == pytest.approx(1.0)
    assert set(DEFAULT_CRITERIA_WEIGHTS) == {
        "depth",
        "skill",
        "balance",
        "decisiveness",
        "tension",
        "diversity",
    }
    assert 0.0 < DEFAULT_PLANNING_WEIGHT <= 0.5
    assert 0.0 < DEFAULT_INTERESTING_THRESHOLD < 0.8
    assert 0.0 < DEFAULT_VERIFIED_GOOD_THRESHOLD < 0.8
    assert DEFAULT_FAMILY_RELIABILITY.get("classic") == 1.0
    for key in ("classic", "pieces", "go"):
        factor = float(DEFAULT_FAMILY_RELIABILITY[key])
        assert 0.0 < factor <= 1.0
    # verified profiles are the held-out target and are not discounted
    assert family_reliability_factor("pieces", "verified", {"pieces": 0.7}) == 1.0
    assert family_reliability_factor("pieces", "proxy", {"pieces": 0.7}) == 1.0
    assert family_reliability_factor("pieces", "full", {"pieces": 0.7}) == 0.7
    assert family_reliability_factor("go", "test", {"go": 0.8}) == 0.8
    meta = calibration_metadata(
        weights=DEFAULT_CRITERIA_WEIGHTS,
        planning_weight=DEFAULT_PLANNING_WEIGHT,
        confidence_z=1.0,
        interesting_threshold=DEFAULT_INTERESTING_THRESHOLD,
        score_lcb=True,
        family="go",
        fidelity="full",
        family_reliability={"go": 0.9},
    )
    assert meta["version"] == CALIBRATION_VERSION
    assert meta["family"] == "go"
    assert meta["family_reliability"] == 0.9
    assert meta["planning_weight"] == DEFAULT_PLANNING_WEIGHT


def test_evaluation_records_calibration_metadata_and_applies_family_factor():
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
        search_eval_sims=0,
        interesting_threshold=0.0,
        family_reliability={"classic": 0.5},
        train_overrides={
            "games_per_round": 8,
            "updates_per_round": 2,
            "channels": 8,
            "emb": 8,
            "hidden": 16,
            "qk_dim": 4,
        },
    )
    rec = evaluate_program(BUILTINS["tic_tac_toe"], cfg)
    assert rec["valid"] is True
    assert rec["calibration_version"] == CALIBRATION_VERSION
    cal = rec["calibration"]
    assert cal["version"] == CALIBRATION_VERSION
    assert cal["family"] == "classic"
    assert cal["family_reliability"] == 0.5
    assert cal["interesting_threshold"] == 0.0
    assert rec["interesting"] is True
    def shrunk(x: float) -> float:
        return max(0.0, min(1.0, 0.5 + 0.5 * (x - 0.5)))

    assert rec["score_point"] == pytest.approx(
        shrunk(rec["score_before_family_calibration"]["point"]), abs=1e-5
    )
    assert rec["score"] == pytest.approx(
        shrunk(rec["score_before_family_calibration"]["lower"]), abs=1e-5
    )
    assert rec["score"] == rec["score_confidence"]["lower"]
    assert rec["score_point"] == rec["score_confidence"]["point"]
    assert rec["score_confidence"]["family_reliability"] == 0.5
    from autogamer.report import format_record

    text = format_record(rec)
    assert f"calibration=v{CALIBRATION_VERSION}" in text
    assert "reliability=0.50" in text
    from autogamer.report import format_benchmark_markdown

    md = format_benchmark_markdown([rec | {"benchmark_name": "tic_tac_toe"}])
    assert "| 1 |" in md and "Calibration v" in md
