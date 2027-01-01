import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from autogamer.cli import main
from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.engine.game import ONGOING
from autogamer.learn import PolicyValueNet, batch_features
from autogamer.learn.export import export_play_model
from autogamer.play_page import (
    PLAY_ENGINE_JS,
    PLAY_MODEL_JS,
    find_play_model,
    generate_play_page,
    render_play_page,
)
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def, player_spec
from autogamer.rules.program import canonical_program, compile_program, program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.search import RunStore


def _record(program):
    return {
        "program_hash": program_hash(program),
        "program": program,
        "summary": program_summary(program),
        "valid": True,
        "fidelity": "full",
        "score": 0.5,
        "criteria": {},
        "descriptors": {},
        "training": {},
        "sample_games": [],
    }


def _make_checkpoint(tmp_path, program, name="model", seed=0, dims=None):
    prog = canonical_program(program)
    compiled = compile_rules(prog)
    from autogamer.learn.features import _scalar_dim

    cfg = {
        "width": compiled.w,
        "height": compiled.h,
        "in_channels": compiled.feature_channels,
        "scalar_dim": _scalar_dim(compiled),
        "channels": 8,
        "emb": 8,
        "hidden": 16,
        "qk_dim": 4,
    }
    if dims:
        cfg.update(dims)
    model = PolicyValueNet.from_config(cfg)
    gen = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.25)
    model.eval()
    path = str(tmp_path / f"{name}.pt")
    torch.save(
        {
            "model_config": cfg,
            "state_dict": model.state_dict(),
            "program": prog,
            "seed": seed,
        },
        path,
    )
    return path, model, prog


def _js_runtime():
    jsc = shutil.which("jsc") or "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
    if Path(jsc).exists():
        return [jsc], ""
    node = shutil.which("node")
    if node:
        return [node], "globalThis.print = console.log;\n"
    pytest.skip("no JavaScript runtime (jsc or node) available")


def _run_js(tmp_path, source, name="model_parity"):
    runtime, prefix = _js_runtime()
    path = tmp_path / f"{name}.js"
    path.write_text(prefix + source, encoding="utf-8")
    out = subprocess.check_output(runtime + [str(path)], text=True)
    return json.loads(out.strip().splitlines()[-1])


def _parity_case(tmp_path, name, program, actions):
    prog = canonical_program(program)
    compiled = compile_rules(prog)
    ckpt, model, _ = _make_checkpoint(tmp_path, prog, name=f"ckpt_{name}")
    payload = export_play_model(ckpt, prog, label=name)

    st = initial_state(compiled)
    states = [st]
    for action in actions:
        assert action in legal_actions(compiled, st), (name, action)
        st = step(compiled, st, action)
        states.append(st)
    x_np, s_np = batch_features(compiled, states)
    with torch.no_grad():
        logits, values = model(torch.from_numpy(x_np), torch.from_numpy(s_np))
    logits = logits.numpy()
    values = values.numpy()

    plan = compile_program(prog)
    script = (
        "globalThis.__RULE_PLAN__ = " + json.dumps(plan) + ";\n"
        + PLAY_ENGINE_JS
        + "\n"
        + PLAY_MODEL_JS
        + "\nvar payload = " + json.dumps(payload) + ";\n"
        + "var program = " + json.dumps(prog) + ";\n"
        + "var game = AutogamerPlay.createGame(program);\n"
        + "var state = AutogamerPlay.createState(game);\n"
        + "var model = AutogamerModel.create(payload);\n"
        + "var seq = " + json.dumps(actions) + ";\n"
        + "var snaps = [];\n"
        + "function snap() {\n"
        + "  var feat = AutogamerModel.features(model, game, state);\n"
        + "  var pred = AutogamerModel.predict(model, game, state);\n"
        + "  var act = AutogamerModel.chooseAction(model, game, state);\n"
        + "  return {x: Array.from(feat.x), s: Array.from(feat.scalars),\n"
        + "          logits: Array.from(pred.logits), value: pred.value, action: act,\n"
        + "          legal: AutogamerPlay.legalActions(game, state)};\n"
        + "}\n"
        + "snaps.push(snap());\n"
        + "for (var i = 0; i < seq.length; i++) {\n"
        + "  state = AutogamerPlay.applyAction(game, state, seq[i]);\n"
        + "  snaps.push(snap());\n"
        + "}\n"
        + "print(JSON.stringify(snaps));\n"
    )
    snaps = _run_js(tmp_path, script, name=f"parity_{name}")
    assert len(snaps) == len(states)
    for i, snap in enumerate(snaps):
        py_state = states[i]
        py_x = x_np[i]
        py_s = s_np[i]
        assert np.allclose(snap["x"], py_x.reshape(-1), atol=1e-5), (name, i, "x")
        assert np.allclose(snap["s"], py_s, atol=1e-5), (name, i, "scalars")
        assert np.allclose(snap["logits"], logits[i], atol=2e-4), (name, i, "logits")
        assert abs(snap["value"] - float(values[i])) < 2e-4, (name, i, "value")
        legal = [int(a) for a in legal_actions(compiled, py_state)]
        assert sorted(snap["legal"]) == sorted(legal)
        if py_state.result == ONGOING and legal:
            best = max(legal, key=lambda a: (float(logits[i][a]), -a))
            assert snap["action"] == best, (name, i, "action")


def _resource_program():
    king = (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),)
    return build_program(
        width=3,
        height=3,
        mode="pieces",
        win_type="majority",
        placement=None,
        movement=None,
        capture=None,
        pieces=(
            piece_def("A", king, cooldown=1),
            piece_def("B", king, max_uses=1),
        ),
        initial_pieces=((0, 0, "A"), (0, 1, "B"), (1, 8, "A"), (1, 7, "B")),
        max_turns=36,
        repetition_limit=None,
    )


def _phase_program():
    obj0 = {
        "win_type": "line",
        "k": 3,
        "directions": ["h", "v", "d1", "d2"],
        "group_diagonal": False,
        "misere": False,
        "expr": None,
    }
    obj1 = {
        "win_type": "goal",
        "k": 0,
        "directions": [],
        "group_diagonal": False,
        "misere": False,
        "expr": None,
        "goal_cells": [4],
        "goal_mode": "any",
    }
    return build_program(
        width=3,
        height=3,
        mode="place",
        max_turns=18,
        phases=[{"advance": {"after_plies": 2}}, {}],
        phase_objectives=[obj0, obj1],
    )


def test_js_model_features_and_logits_match_pytorch(tmp_path):
    ttt = BUILTINS["tic_tac_toe"]
    _parity_case(tmp_path, "ttt", ttt, [4, 0, 8])

    go = BUILTINS["mini_go_7x7"]
    _parity_case(tmp_path, "go", go, [0, 1])

    chess = canonical_program(BUILTINS["simple_chess"])
    c_chess = compile_rules(chess)
    st = initial_state(c_chess)
    chess_actions = []
    for _ in range(3):
        legal = sorted(legal_actions(c_chess, st))
        action = legal[0]
        chess_actions.append(action)
        st = step(c_chess, st, action)
    _parity_case(tmp_path, "chess", chess, chess_actions)

    # cooldown + limited uses: exercises the resource feature planes
    res_prog = _resource_program()
    _parity_case(
        tmp_path,
        "resources",
        res_prog,
        [9 + 0 * 9 + 3, 9 + 8 * 9 + 5, 9 + 1 * 9 + 0, 9 + 7 * 9 + 6],
    )

    # action points: trailing scalar feature is actions_left / action_points
    ap_prog = build_program(
        width=3, height=3, win_type="line", k=3, mode="place", action_points=2, max_turns=18
    )
    c_ap = compile_rules(ap_prog)
    _parity_case(tmp_path, "action_points", ap_prog, [0, c_ap.swap_action])

    # phases: two trailing scalar features are phase and phase_plies
    _parity_case(tmp_path, "phases", _phase_program(), [0, 1])

    # blocked cells: blocked plane, empty plane and blocked-fraction context feature
    blocked_prog = build_program(
        width=3, height=3, blocked=(0,), win_type="line", k=3, mode="place", max_turns=16
    )
    _parity_case(tmp_path, "blocked", blocked_prog, [4, 1])


def test_js_model_features_match_for_hex_and_graph(tmp_path):
    hexp = build_program(
        width=4, height=4, topology="hex", win_type="line", k=3,
        directions=("h", "d1", "d2"), mode="place", max_turns=16,
    )
    _parity_case(tmp_path, "hex", hexp, [0, 4, 1])
    edges = [
        [0, 1], [1, 2], [2, 5], [5, 8], [0, 3], [3, 6], [6, 7], [7, 8],
        [1, 4], [4, 7], [3, 4], [4, 5],
    ]
    p0 = player_spec(win_type="connect", connect_from=[0], connect_to=[8], placement="any")
    p1 = player_spec(win_type="connect", connect_from=[0], connect_to=[8], placement="any")
    graph = build_program(
        width=3, height=3, topology="graph", edges=edges, win_type="connect",
        p0_rules=p0, p1_rules=p1, max_turns=18,
    )
    _parity_case(tmp_path, "graph", graph, [0, 3, 1])
    hex_piece = BUILTINS["hex_chess_4x4"]
    c_hp = compile_rules(hex_piece)
    st_hp = initial_state(c_hp)
    hp_seq = []
    for _ in range(2):
        legal_hp = sorted(legal_actions(c_hp, st_hp))
        hp_seq.append(int(legal_hp[0]))
        st_hp = step(c_hp, st_hp, hp_seq[-1])
    _parity_case(tmp_path, "hex_piece", hex_piece, hp_seq)
    reserve_prog = build_program(
        width=4, height=4, win_type="majority", mode="both", placement=None,
        movement="any", capture="replacement", initial="corners", max_turns=32,
        reserve={"initial": [1, 1], "capture_to_reserve": True},
    )
    _parity_case(tmp_path, "reserve", reserve_prog, [4, 11])
    chain_prog = build_program(
        width=4, height=4, win_type="line", k=3, directions=("h", "v"),
        mode="move", placement=None, movement="king", capture="replacement",
        initial="checker", max_turns=64, chain_capture=True,
    )
    _parity_case(tmp_path, "chain", chain_prog, [17, 36])
    tempo = BUILTINS["tempo_4x4"]
    c_t = compile_rules(tempo)
    st_t = initial_state(c_t)
    t_seq = []
    for a in legal_actions(c_t, st_t)[:1]:
        t_seq.append(int(a))
        st_t = step(c_t, st_t, a)
    t_seq.append(int(legal_actions(c_t, st_t)[0]))
    _parity_case(tmp_path, "tempo", tempo, t_seq)


def test_export_payload_is_compact_and_validates_program(tmp_path):
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    ckpt, _, _ = _make_checkpoint(tmp_path, ttt)
    payload = export_play_model(ckpt, ttt, label="unit model")
    assert payload["format"] == "autogamer.play-model"
    assert payload["version"] == 1
    assert payload["label"] == "unit model"
    assert payload["seed"] == 0
    assert payload["model_config"]["in_channels"] == 5
    assert payload["features"]["channels"] == 5
    assert payload["features"]["context"][7] == 1.0  # line objective bit
    assert set(payload["weights"]) >= {"encoder.0.weight", "value_head.2.bias"}
    assert len(payload["weights"]["type_bias"]) == 3
    # weights are rounded to 8 significant digits, keeping the JSON small
    sample = payload["weights"]["encoder.0.weight"][0][0][0][0]
    assert sample == float(f"{sample:.8g}")

    other = canonical_program(BUILTINS["flip_4x4"])
    with pytest.raises(ValueError, match="was trained for program"):
        export_play_model(ckpt, other)
    with pytest.raises(FileNotFoundError):
        export_play_model(str(tmp_path / "missing.pt"), ttt)

    bad = str(tmp_path / "bad.pt")
    with open(bad, "wb") as f:
        f.write(b"not a torch checkpoint")
    with pytest.raises(ValueError, match="could not load"):
        export_play_model(bad, ttt)


def test_generate_play_page_embeds_detected_and_explicit_model(tmp_path):
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    h = program_hash(ttt)
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    store.save_record(_record(ttt))
    store.close()
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    ckpt0, _, _ = _make_checkpoint(tmp_path, ttt, name="s0", seed=0)
    ckpt1, _, _ = _make_checkpoint(tmp_path, ttt, name="s1", seed=1)
    shutil.copyfile(ckpt0, os.path.join(models_dir, f"{h}_s0.pt"))
    shutil.copyfile(ckpt1, os.path.join(models_dir, f"{h}_s1.pt"))

    found = find_play_model(run_dir, h)
    assert found is not None
    assert found[0] == os.path.join(models_dir, f"{h}_s0.pt")
    assert found[1] == "trained model, seed 0"

    out = generate_play_page(run_dir, h)
    text = open(out, encoding="utf-8").read()
    assert "window.__PLAY_MODEL__ = {" in text
    assert '"format":"autogamer.play-model"' in text
    assert '<option value="model" selected>Trained model</option>' in text
    assert '<option value="bot">Practice bot</option>' in text
    assert '<option value="human">Two players</option>' in text
    assert "the trained policy (trained model, seed 0)" in text
    assert "AutogamerModel" in text
    assert "http://" not in text and "https://" not in text and "<script src" not in text
    payload_json = (
        text.split("window.__PLAY_MODEL__ = ", 1)[1].split(";</script>", 1)[0]
    )
    payload = json.loads(payload_json)
    assert payload["program_hash"] == h
    assert payload["label"] == "trained model, seed 0"

    # highest preference: verified model directory wins over full models
    verified_dir = os.path.join(models_dir, "verified")
    os.makedirs(verified_dir, exist_ok=True)
    shutil.copyfile(ckpt1, os.path.join(verified_dir, f"{h}_s1.pt"))
    found = find_play_model(run_dir, h)
    assert found == (
        os.path.join(verified_dir, f"{h}_s1.pt"),
        "verified model, seed 1",
    )
    assert find_play_model(run_dir, h, seed=0)[0] == os.path.join(models_dir, f"{h}_s0.pt")
    out_v = generate_play_page(run_dir, h, out_path=str(tmp_path / "verified.html"))
    text_v = open(out_v, encoding="utf-8").read()
    assert "the trained policy (verified model, seed 1)" in text_v

    # explicit checkpoint + explicit seed
    out_seed = generate_play_page(
        run_dir, h, out_path=str(tmp_path / "seed0.html"), model_path=ckpt0
    )
    text_seed = open(out_seed, encoding="utf-8").read()
    assert "the trained policy (s0.pt)" in text_seed
    assert "window.__PLAY_MODEL__ = {" in text_seed

    # heuristic-only page
    out_plain = generate_play_page(
        run_dir, h, out_path=str(tmp_path / "plain.html"), include_model=False
    )
    text_plain = open(out_plain, encoding="utf-8").read()
    assert "window.__PLAY_MODEL__ = null;" in text_plain
    assert '<option value="model"' not in text_plain
    assert '<option value="bot" selected>Practice bot</option>' in text_plain
    assert "not the trained model" in text_plain

    # a checkpoint for a different program is rejected
    other = canonical_program(BUILTINS["flip_4x4"])
    other_ckpt, _, _ = _make_checkpoint(tmp_path, other, name="other")
    with pytest.raises(ValueError, match="was trained for program"):
        generate_play_page(run_dir, h, model_path=other_ckpt)


def test_generate_play_page_rejects_mismatched_model(tmp_path, capsys):
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    flip = canonical_program(BUILTINS["flip_4x4"])
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    store.save_record(_record(flip))
    store.close()
    ckpt, _, _ = _make_checkpoint(tmp_path, ttt)
    with pytest.raises(ValueError, match="was trained for program"):
        generate_play_page(run_dir, program_hash(flip), model_path=ckpt)
    rc = main(["play", run_dir, program_hash(flip), "--model", ckpt])
    assert rc == 1
    assert "was trained for program" in capsys.readouterr().err


def test_play_cli_model_flags_and_auto_detection(tmp_path, capsys):
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    h = program_hash(ttt)
    run_dir = str(tmp_path / "run")
    store = RunStore(run_dir)
    store.save_record(_record(ttt))
    store.close()
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    ckpt0, _, _ = _make_checkpoint(tmp_path, ttt, name="cli0", seed=0)
    shutil.copyfile(ckpt0, os.path.join(models_dir, f"{h}_s0.pt"))

    out = str(tmp_path / "auto.html")
    rc = main(["play", run_dir, h, "--out", out])
    assert rc == 0
    assert capsys.readouterr().out.strip() == out
    assert "window.__PLAY_MODEL__ = {" in open(out, encoding="utf-8").read()

    out_no = str(tmp_path / "nomodel.html")
    rc = main(["play", run_dir, h, "--out", out_no, "--no-model"])
    assert rc == 0
    capsys.readouterr()
    assert "window.__PLAY_MODEL__ = null;" in open(out_no, encoding="utf-8").read()

    # --model overrides auto-detection and accepts an arbitrary checkpoint path
    out_model = str(tmp_path / "explicit.html")
    rc = main(["play", run_dir, h, "--out", out_model, "--model", ckpt0, "--seed", "3"])
    assert rc == 0
    capsys.readouterr()
    assert "the trained policy (cli0.pt)" in open(out_model, encoding="utf-8").read()

    rc = main(["play", run_dir, h, "--out", str(tmp_path / "bad.html"), "--model", str(tmp_path / "nope.pt")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_render_play_page_without_model_stays_heuristic_only():
    ttt = canonical_program(BUILTINS["tic_tac_toe"])
    text = render_play_page(_record(ttt), run_name="demo")
    assert "window.__PLAY_MODEL__ = null;" in text
    assert '<option value="bot" selected>Practice bot</option>' in text
    assert '<option value="model"' not in text
    assert "not the trained model" in text
