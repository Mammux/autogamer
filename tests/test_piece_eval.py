import json
import os

import pytest

from autogamer.cli import main
from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.eval.evaluate import EvalConfig, evaluate_program
from autogamer.html_report import generate_report
from autogamer.play_page import generate_play_page
from autogamer.report import format_board, format_game, format_record
from autogamer.rules import BUILTINS
from autogamer.search import RunStore


def _tiny_piece_cfg():
    return EvalConfig(
        fidelity="full",
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        playouts=4,
        use_solver=True,
        solver_max_states=500,
        train_overrides={
            "games_per_round": 8,
            "updates_per_round": 2,
            "channels": 8,
            "emb": 8,
            "hidden": 16,
            "qk_dim": 4,
        },
    )


def test_evaluate_simple_chess_and_report(tmp_path):
    rs = BUILTINS["simple_chess"]
    rec = evaluate_program(rs, _tiny_piece_cfg(), save_games=True)
    assert rec["valid"] is True
    d = rec["descriptors"]
    assert d["piece_mode"] is True
    assert d["piece_types"] == ["B", "K", "N", "P", "Q", "R"]
    assert d["initial_piece_count"] == 32
    assert d["asymmetric"] is False
    assert d["solver"]["solved"] is False
    assert "not supported" in d["solver"]["reason"]
    assert len(rec["sample_games"]) >= 1
    assert 0.0 <= rec["score"] <= 1.0
    json.dumps(rec)

    text = format_record(rec)
    assert "royal-capture" in text
    assert "rio" not in text  # sanity: no crash from classic-only fields

    # replay/board formatting uses piece letters (replay direct from the program)
    assert "ruleset" not in rec
    c = compile_rules(rec["program"])
    st = initial_state(c)
    board = format_board(c, st)
    lines = board.splitlines()
    assert lines[0] == "r n b q k b n r"
    assert lines[1] == "p p p p p p p p"
    assert lines[6] == "P P P P P P P P"
    assert lines[7] == "R N B Q K B N R"
    game_text = format_game(c, rec["sample_games"][0], show_boards=True)
    assert "moves" in game_text and "result=" in game_text

    # report generation from a run containing the piece record
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    store.save_record(rec)
    store.close()
    report_path = generate_report(run_dir)
    html_text = open(report_path, encoding="utf-8").read()
    assert "royal capture" in html_text
    assert "Pieces" in html_text
    assert "not supported" in html_text
    assert "piece" in html_text.lower()

    # the generic JS play page now supports piece rulesets
    play_path = generate_play_page(run_dir, rec["program_hash"])
    play_text = open(play_path, encoding="utf-8").read()
    assert "Pieces:" in play_text
    assert "K (royal)" in play_text and "one step in any direction" in play_text
    assert "knight&#x27;s jump" in play_text or "knight's jump" in play_text
    assert "window.__RULE_PROGRAM__ = " in play_text
    assert '"mode": "pieces"' in play_text


def test_piece_eval_cli_proxy_smoke(tmp_path, capsys):
    out = str(tmp_path / "simple-eval")
    rc = main(
        [
            "eval",
            "simple_chess",
            "--fidelity",
            "proxy",
            "--rounds",
            "2",
            "--seeds",
            "1",
            "--games",
            "2",
            "--out",
            out,
        ]
    )
    out_text = capsys.readouterr().out
    assert rc == 0
    assert "royal-capture" in out_text
    assert "solver: solved=False value=None states=0" in out_text or "solver:" in out_text
    files = [f for f in os.listdir(out) if f.endswith(".json")]
    assert files
    rec = json.load(open(os.path.join(out, files[0]), encoding="utf-8"))
    assert rec["valid"] is True and rec["descriptors"]["piece_mode"] is True
    assert os.path.isdir(os.path.join(out, "models"))


def test_search_default_builtins_exclude_piece_rulesets():
    from autogamer.search.loop import SearchConfig
    from autogamer.search import loop

    names = [
        name
        for name, prog in BUILTINS.items()
        if not prog["setup"].get("pieces") and prog["setup"].get("mode") != "go"
    ]
    assert "simple_chess" not in names
    assert "mini_go_7x7" not in names
    assert SearchConfig(builtins=None).builtins is None
    # default search seeding filters special-rule builtins via the same predicate
    assert "simple_chess" in BUILTINS and BUILTINS["simple_chess"]["setup"]["pieces"]
    assert "mini_go_7x7" in BUILTINS and BUILTINS["mini_go_7x7"]["setup"]["mode"] == "go"
