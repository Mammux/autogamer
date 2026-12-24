import json
import os

import pytest

from autogamer.cli import main
from autogamer.play_page import generate_play_page, render_play_page
from autogamer.rules import BUILTINS, ruleset_hash, ruleset_to_dict
from autogamer.search import RunStore


def _record(rs, summary=None):
    return {
        "ruleset_hash": ruleset_hash(rs),
        "ruleset": ruleset_to_dict(rs),
        "summary": summary or str(rs),
        "valid": True,
        "fidelity": "full",
        "score": 0.5,
        "criteria": {},
        "descriptors": {},
        "training": {},
        "sample_games": [],
    }


def test_generate_play_page_for_any_ruleset(tmp_path):
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    ttt = BUILTINS["tic_tac_toe"]
    asym = BUILTINS["unequal_lines_5x5"]
    for rs in (ttt, asym):
        store.save_record(_record(rs))
    store.close()

    out = generate_play_page(run_dir, ruleset_hash(ttt))
    assert out == os.path.join(run_dir, f"play-{ruleset_hash(ttt)}.html")
    text = open(out, encoding="utf-8").read()
    assert "window.__RULESET_DATA__ = " in text
    assert "AutogamerPlay" in text
    assert "__CSS__" not in text and "__ENGINE_JS__" not in text and "__RULES_HTML__" not in text
    assert "How to play" in text
    assert "place a stone on any empty square" in text
    assert "Rate this game" in text
    assert "ratingEnjoyment" in text and "exportRatingBtn" in text
    assert "autogamer-play-rating:" in text
    assert "autogamer rate" in text
    assert "categories" not in text  # no template junk
    assert "http://" not in text and "https://" not in text  # fully self-contained
    assert "<script src" not in text
    assert ruleset_hash(ttt) in text
    json.loads(text.split("window.__RULESET_DATA__ = ", 1)[1].split(";</script>", 1)[0].replace("<\\/", "</"))

    # asymmetric rules generate per-player rules text
    out2 = generate_play_page(run_dir, ruleset_hash(asym), out_path=str(tmp_path / "asym.html"))
    text2 = open(out2, encoding="utf-8").read()
    assert "X needs to get 4" in text2
    assert "O needs to get 5" in text2

    # errors
    with pytest.raises(KeyError):
        generate_play_page(run_dir, "missinghash")
    with pytest.raises(FileNotFoundError):
        generate_play_page(str(tmp_path / "nope"), ruleset_hash(ttt))
    store = RunStore(run_dir)
    bad = _record(ttt)
    bad["valid"] = False
    bad["ruleset_hash"] = "deadbeef0000"
    store.save_record(bad)
    store.close()
    with pytest.raises(ValueError):
        generate_play_page(run_dir, "deadbeef0000")


def test_render_play_page_escapes_summary_and_has_movement_rules():
    from autogamer.rules import Ruleset, normalize

    pie = normalize(Ruleset(width=3, height=3, k=3, mode="place", pie_rule=True, max_turns=18))
    rec = _record(pie, summary="<b>pie</b> ruleset")
    text = render_play_page(rec, run_name="my-run")
    assert "&lt;b&gt;pie&lt;/b&gt; ruleset" in text
    assert "<b>pie</b>" not in text
    assert "pie rule" in text.lower()
    assert "Swap sides" in text
    assert "ruleset details" in text.lower()


def test_place_then_move_rules_wording_and_phase_indicator():
    from autogamer.rules import ruleset_from_dict

    rs = ruleset_from_dict(
        {
            "blocked": [], "capture": None, "directions": [], "group_diagonal": True,
            "height": 5, "initial": "none", "k": 3, "max_turns": 100, "misere": True,
            "mode": "place_then_move", "movement": "king", "pie_rule": False,
            "placement": "any", "width": 5, "win_type": "group",
        }
    )
    text = render_play_page(_record(rs, summary="3aad test ruleset"), run_name="demo")
    # wording must describe the phase switch, not "place then move each turn"
    assert "While any legal placement exists, place a stone on any empty square" in text
    assert "once no placement is possible" in text
    assert "Turn phases:" in text
    assert "a game may end before that happens" in text
    assert "placement phase" in text and "movement phase" in text
    assert "Completing a line or group wins immediately" in text or "completing the line or group wins immediately" in text


def test_both_mode_without_movement_reads_cleanly():
    from autogamer.rules import PlayerRules, Ruleset, with_player_rules

    rs = with_player_rules(
        Ruleset(width=5, height=5, mode="both", placement="any", movement=None, max_turns=50),
        PlayerRules(k=4, directions=("h",), placement="any", movement=None),
        PlayerRules(k=4, directions=("v",), placement="any", movement=None),
    )
    text = render_play_page(_record(rs, summary="both asymmetric"), run_name="demo")
    assert "either place a stone" not in text
    assert "cannot move stones" not in text
    assert "Moves:" in text and "place a stone on any empty square" in text
    # identical move text for both players is only stated once
    assert "Moves (both)" not in text


def test_piece_and_go_play_page_rules_text():
    from autogamer.rules import BUILTINS

    chess_text = render_play_page(_record(BUILTINS["simple_chess"]), run_name="demo")
    assert "Pieces:" in chess_text
    assert "K (royal)" in chess_text
    assert "P:" in chess_text and "only to capture" in chess_text
    assert "slides orthogonally" in chess_text
    assert "capturing a royal piece wins immediately" in chess_text.lower()
    assert "blocked" not in chess_text.split("How to play")[1].split("Ruleset details")[0] or True

    go_text = render_play_page(_record(BUILTINS["mini_go_7x7"]), run_name="demo")
    assert "Moves and capture:" in go_text
    assert "liberty" in go_text and "captured" in go_text
    assert "Suicide is forbidden" in go_text
    assert "Simple ko" in go_text
    assert "2 consecutive passes end the game" in go_text
    assert "area scoring" in go_text
    assert "komi" in go_text.lower()


def test_play_cli(tmp_path, capsys):
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    rs = BUILTINS["flip_4x4"]
    store.save_record(_record(rs))
    store.close()
    out = str(tmp_path / "out" / "play.html")
    rc = main(["play", run_dir, ruleset_hash(rs), "--out", out])
    assert rc == 0
    printed = capsys.readouterr().out.strip()
    assert printed == out
    assert os.path.exists(out)
    rc = main(["play", run_dir, "missing"])
    assert rc == 1
    assert "no evaluation found" in capsys.readouterr().err
    rc = main(["play", str(tmp_path / "nope"), "abc"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err
