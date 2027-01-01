import json
import os

import pytest

from autogamer.cli import main
from autogamer.engine import compile_rules, decode_action, initial_state, legal_actions, position_key, step
from autogamer.engine.game import DRAW, ONGOING, State
from autogamer.eval.evaluate import EvalConfig, evaluate_program
from autogamer.html_report import generate_report
from autogamer.play_page import generate_play_page
from autogamer.report import format_board, format_game
from autogamer.rules import BUILTINS
from autogamer.rules.program import canonical_program, compile_program, program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import structural_program_errors, validate_program_playable
from tests.program_helpers import make_program, normalize
from autogamer.search import RunStore


def _go(width, height, **kw):
    defaults = dict(
        width=width,
        height=height,
        mode="go",
        placement=None,
        movement=None,
        capture=None,
        komi=0.0,
        ko_rule="simple",
        allow_suicide=False,
        passes_to_end=2,
        max_turns=4 * width * height,
        repetition_limit=None,
    )
    defaults.update(kw)
    return make_program(**defaults)


def _state(c, p0, p1, turn, hist=None, passes=0, ply=0, result=ONGOING):
    history = hist if hist is not None else (position_key(c, p0, p1, turn),)
    return State(p0, p1, turn, ply, history, result, passes=passes)


def test_mini_go_ruleset_schema_and_validation():
    prog = BUILTINS["mini_go_7x7"]
    assert structural_program_errors(prog) == []
    setup = prog["setup"]
    assert setup["mode"] == "go" and prog["players"][0]["win_type"] == "area"
    assert setup["komi"] == 0.5 and setup["ko_rule"] == "simple" and not setup["allow_suicide"]
    assert setup["passes_to_end"] == 2 and setup["max_turns"] == 240 and setup["repetition_limit"] is None
    assert canonical_program(prog) == prog
    assert "area-score-Go" in program_summary(prog)
    assert compile_program(prog)["program_hash"] == program_hash(prog)

    assert any("ko_rule" in e for e in structural_program_errors(_go(5, 5, ko_rule="bogus")))
    assert any("passes_to_end" in e for e in structural_program_errors(_go(5, 5, passes_to_end=0)))
    assert any("max_turns" in e for e in structural_program_errors(_go(5, 5, max_turns=3000)))
    assert any("komi" in e for e in structural_program_errors(_go(5, 5, komi=float("nan"))))
    assert validate_program_playable(prog, playouts=3, seed=0)[0] is True


def test_misere_go_is_rejected_and_misere_is_visible_in_summary_and_rules():
    prog = _go(
        4, 3, win_type="majority", misere=True, komi=0.5,
        passes_to_end=3, max_turns=24,
    )
    errs = structural_program_errors(prog)
    assert any("misere Go objectives are not supported" in e for e in errs)
    assert validate_program_playable(prog, playouts=2, seed=0)[0] is False
    # the same Go majority setup without misere remains valid
    normal = _go(
        4, 3, win_type="majority", misere=False, komi=0.5,
        passes_to_end=3, max_turns=24,
    )
    assert structural_program_errors(normal) == []
    # summary and play-page rules make misere visible without opening the program
    from autogamer.play_page import render_play_page

    summary = program_summary(prog)
    assert "misere" in summary.lower()
    rec = {
        "program_hash": program_hash(prog),
        "program": prog,
        "summary": summary,
        "valid": True,
    }
    text = render_play_page(rec, run_name="demo")
    assert "FEWER stones" in text
    assert "Misère:" in text
    assert "lower final score wins" in text


def test_go_capture_groups_and_suicide():
    c = compile_rules(BUILTINS["mini_go_7x7"])
    # 7x7: single white stone at 24 is surrounded by black at 17,23,31; black plays 25
    p0 = (1 << 17) | (1 << 23) | (1 << 31)
    p1 = (1 << 24)
    st = _state(c, p0, p1, 0)
    assert 25 in legal_actions(c, st)
    nxt = step(c, st, 25)
    assert not (nxt.p1 & (1 << 24))
    assert nxt.p0 & (1 << 25) and not (nxt.p0 & (1 << 24))

    # group of two white stones 24,25 with last liberty 32: black at 32 captures both
    p0 = (1 << 17) | (1 << 23) | (1 << 31) | (1 << 18) | (1 << 26)
    p1 = (1 << 24) | (1 << 25)
    st = _state(c, p0, p1, 0)
    assert 32 in legal_actions(c, st)
    nxt = step(c, st, 32)
    assert not (nxt.p1 & ((1 << 24) | (1 << 25)))
    assert nxt.p0 & (1 << 32)

    # suicide forbidden: white stones surround empty 24, black to move cannot play 24
    p1 = (1 << 17) | (1 << 23) | (1 << 25) | (1 << 31)
    st = _state(c, 0, p1, 0)
    acts = legal_actions(c, st)
    assert 24 not in acts
    assert c.pass_action in acts  # pass is always legal

    # suicide allowed: placing at 24 removes black's own stone again
    c_sui = compile_rules(_go(7, 7, allow_suicide=True))
    st_sui = _state(c_sui, 0, p1, 0)
    assert 24 in legal_actions(c_sui, st_sui)
    nxt = step(c_sui, st_sui, 24)
    assert not (nxt.p0 & (1 << 24)) and nxt.p1 == p1
    assert nxt.turn == 1 and nxt.passes == 0


def test_go_ko_rules():
    # 4x4 ko shape.  Board A: black stones 1,4,9; white stones 2,5,7,10; black to move.
    p0 = (1 << 1) | (1 << 4) | (1 << 9)
    p1 = (1 << 2) | (1 << 5) | (1 << 7) | (1 << 10)
    c = compile_rules(_go(4, 4, ko_rule="simple"))
    st_a = _state(c, p0, p1, 0)
    key_a = position_key(c, p0, p1, 0)
    assert 6 in legal_actions(c, st_a)
    st_b = step(c, st_a, 6)  # black captures white at 5; white to move
    assert st_b.turn == 1
    assert not (st_b.p1 & (1 << 5)) and (st_b.p0 & (1 << 6))
    assert 5 not in legal_actions(c, st_b)  # immediate ko recapture is forbidden
    assert c.pass_action in legal_actions(c, st_b)

    # with an older copy of the position in history, simple ko still allows recapture
    hist = (key_a, 123456, position_key(c, st_b.p0, st_b.p1, 1))
    st_b_old = _state(c, st_b.p0, st_b.p1, 1, hist=hist)
    assert 5 in legal_actions(c, st_b_old)

    c_super = compile_rules(_go(4, 4, ko_rule="superko"))
    st_b_super = _state(c_super, st_b.p0, st_b.p1, 1, hist=hist)
    assert 5 not in legal_actions(c_super, st_b_super)  # positional superko
    # no ko rule allows immediate recapture
    c_none = compile_rules(_go(4, 4, ko_rule="none"))
    st_b_none = _state(c_none, st_b.p0, st_b.p1, 1, hist=(key_a, position_key(c_none, st_b.p0, st_b.p1, 1)))
    assert 5 in legal_actions(c_none, st_b_none)


def test_go_passes_and_area_scoring():
    # 3x3 with one stone each touching the same neutral region: 1 vs 1
    c = compile_rules(_go(3, 3, komi=0.0, max_turns=9))
    st = _state(c, 1 << 0, 1 << 2, 0)
    assert decode_action(c, c.pass_action)[0] == "pass"
    st1 = step(c, st, c.pass_action)
    assert st1.turn == 1 and st1.passes == 1 and st1.result == ONGOING
    st2 = step(c, st1, c.pass_action)
    assert st2.passes == 2 and st2.result == DRAW

    # komi 0.5 goes to O: 1 vs 1 + 0.5 -> O wins
    c_k = compile_rules(_go(3, 3, komi=0.5, max_turns=9))
    st = _state(c_k, 1 << 0, 1 << 2, 0)
    st = step(c_k, st, c_k.pass_action)
    st = step(c_k, st, c_k.pass_action)
    assert st.result == 1

    # territory: O stone at cell 0, X stone at cell 2, empties split? on 3x3 one
    # connected empty region touches both -> neutral.  A board with only X stone:
    # all empty points are bordered only by X -> X gets the whole board and wins.
    c2 = compile_rules(_go(3, 3, komi=0.5, max_turns=9))
    st = _state(c2, 1 << 4, 0, 0)
    st = step(c2, st, c2.pass_action)
    st = step(c2, st, c2.pass_action)
    assert st.result == 0

    # a placement resets the consecutive pass counter
    st = _state(c, 1 << 0, 1 << 2, 0)
    st = step(c, st, c.pass_action)  # O to move, 1 pass
    non_pass = [a for a in legal_actions(c, st) if a != c.pass_action]
    assert non_pass
    st = step(c, st, non_pass[0])
    assert st.passes == 0 and st.turn == 0
    st = step(c, st, c.pass_action)
    assert st.passes == 1 and st.result == ONGOING
    st = step(c, st, c.pass_action)
    assert st.result in (0, 1, DRAW)

    # move limit resolves by area score even without two passes
    st = _state(c, 1 << 0, 1 << 2, 0, ply=8)
    st = step(c, st, c.pass_action)
    assert st.ply == 9 and st.result == DRAW  # 1-1 tie score


def test_go_eval_report_and_replay(tmp_path):
    rs = BUILTINS["mini_go_7x7"]
    cfg = EvalConfig(
        fidelity="full",
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        playouts=2,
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
    rec = evaluate_program(rs, cfg, save_games=True)
    assert rec["valid"] is True
    d = rec["descriptors"]
    assert d["go_mode"] is True and d["piece_mode"] is False
    assert d["komi"] == 0.5 and d["ko_rule"] == "simple"
    assert d["passes_to_end"] == 2 and d["allow_suicide"] is False
    assert d["solver"]["solved"] is False and "not supported" in d["solver"]["reason"]
    assert len(rec["sample_games"]) >= 1
    json.dumps(rec)

    assert "ruleset" not in rec
    c = compile_rules(rec["program"])
    st = initial_state(c)
    board = format_board(c, st)
    assert len(board.splitlines()) == 7 + 1
    game_text = format_game(c, rec["sample_games"][0], show_boards=True)
    assert "places at" in game_text and "result=" in game_text

    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    store.save_record(rec)
    store.close()
    report_path = generate_report(run_dir)
    html_text = open(report_path, encoding="utf-8").read()
    assert "area score" in html_text
    assert "Go rules" in html_text
    assert "not supported" in html_text

    play_path = generate_play_page(run_dir, rec["program_hash"])
    play_text = open(play_path, encoding="utf-8").read()
    assert "Moves and capture:" in play_text
    assert "Suicide is forbidden" in play_text
    assert "Simple ko" in play_text
    assert "2 consecutive passes end the game" in play_text
    assert "area scoring" in play_text
    assert "window.__RULE_PROGRAM__ = " in play_text
    assert '"mode": "go"' in play_text


def test_go_eval_cli_proxy(tmp_path, capsys):
    out = str(tmp_path / "go-eval")
    rc = main(
        [
            "eval",
            "mini_go_7x7",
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
    text = capsys.readouterr().out
    assert rc == 0
    assert "area-score-Go" in text
    files = [f for f in os.listdir(out) if f.endswith(".json")]
    assert files
    rec = json.load(open(os.path.join(out, files[0]), encoding="utf-8"))
    assert rec["valid"] is True and rec["descriptors"]["go_mode"] is True
    assert os.path.isdir(os.path.join(out, "models"))
