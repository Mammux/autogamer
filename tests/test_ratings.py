import json

import pytest

from autogamer.cli import main
from autogamer.human_ratings import calibrate_weights, normalize_rating, summarize_ratings
from autogamer.search import RunStore
from autogamer.rules import build_program


def _record(h, criteria_vals):
    d, s, b, de, t, di = criteria_vals
    criteria = {
        "depth": {
            "score": d, "count": 0.0, "per_seed_counts": [], "solved_factor": 1.0,
            "mean_curve": [], "curves": [], "raw_depth_count": 0.0, "robust": False,
        },
        "skill": {
            "score": s, "band_score": s, "win_rate": s, "draw_rate": 0.0, "loss_rate": 0.0,
            "wins": 0, "losses": 0, "draws": 0, "ci95": [0.0, 1.0],
        },
        "balance": {
            "score": b, "raw": b, "p0_win_rate": 0.5, "p1_win_rate": 0.5,
            "draw_rate": 0.0, "solver_forced_win": False,
        },
        "decisiveness": {"score": de, "draw_rate": 0.0},
        "tension": {"score": t, "games_with_trace": 0, "mean_lead_changes": 0.0, "comeback_rate": 0.0},
        "diversity": {
            "score": di, "viable_fraction": di, "viable_openings": [],
            "solver_optimal_fraction": None, "unique_state_ratio": 1.0,
        },
    }
    return {
        "program_hash": h,
        "program": build_program(width=4, height=4, k=3, mode="place", max_turns=32),
        "summary": f"ruleset {h}",
        "valid": True,
        "errors": [],
        "fidelity": "full",
        "score": 0.5,
        "interesting": False,
        "criteria": criteria,
        "descriptors": {
            "strong_mean_length": 10.0,
            "solver": {"solved": False, "value": None, "states": 0, "optimal_actions": None},
            "random": {},
            "rule_usage": {"declared": ["placement"], "dead": [], "exercised_fraction": 1.0},
        },
        "training": {"rounds": 4, "seeds": 1, "train_overrides": {}},
        "sample_games": [],
        "config": {},
    }


def test_normalize_and_summarize_rating():
    r = normalize_rating(
        {
            "program_hash": "abc123",
            "enjoyment": "4",
            "would_play_again": "yes",
            "fairness": "balanced",
            "verdict": "just_right",
            "comment": "  nice pacing  ",
        }
    )
    assert r["enjoyment"] == 4
    assert r["would_play_again"] is True
    assert r["comment"] == "nice pacing"
    s = summarize_ratings(
        [r, normalize_rating({"program_hash": "abc123", "enjoyment": 2, "fairness": "first"})]
    )
    assert s["count"] == 2
    assert s["enjoyment_avg"] == 3.0
    assert s["would_play_again_rate"] == 0.5
    assert s["fairness"] == {"balanced": 1, "first": 1}
    with pytest.raises(ValueError):
        normalize_rating({"program_hash": "x", "enjoyment": 9})
    with pytest.raises(ValueError):
        normalize_rating({"enjoyment": 3})
    with pytest.raises(ValueError):
        normalize_rating({"program_hash": "x", "fairness": "sideways"})
    with pytest.raises(ValueError):
        normalize_rating({"ruleset_hash": "legacy", "enjoyment": 3})


def test_calibrate_weights_recovers_enjoyment_direction():
    recs = [
        _record("a", (0.9, 0.2, 0.1, 0.2, 0.1, 0.1)),
        _record("b", (0.2, 0.9, 0.9, 0.8, 0.7, 0.6)),
        _record("c", (0.1, 0.1, 0.2, 0.1, 0.2, 0.1)),
        _record("d", (0.3, 0.8, 0.8, 0.7, 0.8, 0.5)),
    ]
    summaries = {
        "a": {"enjoyment_avg": 1.0},
        "b": {"enjoyment_avg": 5.0},
        "c": {"enjoyment_avg": 1.5},
        "d": {"enjoyment_avg": 4.5},
    }
    out = calibrate_weights(recs, summaries, alpha=0.5)
    assert out["samples"] == 4
    w = out["weights"]
    assert set(w) == {"depth", "skill", "balance", "decisiveness", "tension", "diversity"}
    assert abs(sum(w.values()) - 1.0) < 1e-3
    # skill/balance/tension vary most with enjoyment in this toy set
    assert w["skill"] > w["depth"]
    assert calibrate_weights(recs, {})["samples"] == 0


def test_rate_import_export_calibrate_and_show_cli(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    recs = [
        _record("h1", (0.9, 0.2, 0.1, 0.2, 0.1, 0.1)),
        _record("h2", (0.2, 0.9, 0.9, 0.8, 0.7, 0.6)),
        _record("h3", (0.1, 0.1, 0.2, 0.1, 0.2, 0.1)),
    ]
    for r in recs:
        store.save_record(r)
    store.close()

    assert main(["rate", run_dir, "h1", "--enjoyment", "1", "--fairness", "second"]) == 0
    assert main([
        "rate", run_dir, "h2", "--enjoyment", "5", "--would-play-again",
        "--fairness", "balanced", "--verdict", "just_right", "--comment", "fun",
    ]) == 0
    assert main(["rate", run_dir, "missing", "--enjoyment", "3"]) == 1
    capsys.readouterr()

    export_path = str(tmp_path / "ratings.json")
    assert main(["rate", run_dir, "--export", export_path]) == 0
    capsys.readouterr()
    exported = json.load(open(export_path))
    assert len(exported) == 2

    run2 = str(tmp_path / "run2")
    store2 = RunStore(run2)
    for r in recs:
        store2.save_record(r)
    store2.close()
    assert main(["rate", run2, "--import", export_path]) == 0
    capsys.readouterr()
    store2 = RunStore(run2)
    assert len(store2.ratings()) == 2
    assert store2.rating_summary()["h2"]["enjoyment_avg"] == 5.0
    store2.close()

    rc = main(["calibrate", run2])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["samples"] == 2
    assert abs(sum(data["weights"].values()) - 1.0) < 1e-3

    # importing a single rating object works too
    single = str(tmp_path / "one.json")
    json.dump({"program_hash": "h3", "enjoyment": 3, "fairness": "balanced"}, open(single, "w"))
    assert main(["rate", run2, "--import", single]) == 0
    capsys.readouterr()
    store2 = RunStore(run2)
    assert store2.rating_summary()["h3"]["count"] == 1
    store2.close()

    rc = main(["show", run2, "--fidelity", "any"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "human" in out and "5.0★" in out
    rc = main(["show", run2, "--fidelity", "any", "--hash", "h2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "human rating:" in out
