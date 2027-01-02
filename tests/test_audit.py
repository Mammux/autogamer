import json
import os

from autogamer.audit import audit_run, format_audit
from autogamer.cli import main
from autogamer.eval.evaluate import EvalConfig
from autogamer.search import SearchConfig, run_search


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


def _tiny_search():
    return SearchConfig(
        budget_seconds=60.0,
        seed=1,
        builtins=["tic_tac_toe"],
        seed_full_top=1,
        max_candidates=1,
        promote_threshold=0.0,
        promote_batch=1,
        min_full_seconds=0.0,
        initial_full_estimate=0.2,
        proxy_config=_tiny("proxy"),
        full_config=_tiny("full"),
    )


def test_audit_run_and_cli(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    run_search(run_dir, _tiny_search())
    report = audit_run(run_dir)
    assert report["funnel"]["full"]["total"] >= 1
    assert report["funnel"]["full"]["valid"] >= 1
    assert report["quality"]["full_scores"]["count"] >= 1
    assert report["quality"]["top"]
    assert report["coverage"]["programs"] >= 1
    assert "family:classic" in report["coverage"]["features"]
    assert report["diversity"]["families"].get("classic", 0) >= 1
    assert report["lineage"]["lineage_rows"] >= 1
    assert "seed" in report["operators"]
    assert report["run"]["operator_allocation"] == "bandit"
    assert "operator_bandit_stats" in report["run"]
    text = format_audit(report)
    assert "Audit:" in text and "Funnel:" in text and "Coverage:" in text
    assert "Operators (from lineage):" in text

    out = str(tmp_path / "audit.txt")
    assert main(["audit", run_dir, "--out", out]) == 0
    printed = capsys.readouterr().out
    assert "Audit:" in printed
    assert os.path.exists(out)
    assert main(["audit", run_dir, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["funnel"]["full"]["valid"] >= 1
    assert main(["audit", str(tmp_path / "missing")]) == 1
    assert "not found" in capsys.readouterr().err
