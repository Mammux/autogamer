import json
import os

import torch

import pytest

from autogamer.cli import _apply_model_options, build_parser, main
from autogamer.engine import compile_rules
from autogamer.eval.evaluate import EvalConfig, evaluate_program, proxy_config
from autogamer.learn.device import (
    describe_device,
    device_key,
    device_rows,
    model_device,
    resolve_device,
)
from autogamer.learn.train import TrainingConfig, train
from autogamer.rules import BUILTINS
from autogamer.search.cache import config_fingerprint


class _FakeDirectML:
    def __init__(self, count=1, name="AMD Radeon RX 5700 XT"):
        self.count = count
        self.name = name

    def device_count(self):
        return self.count

    def device(self, index=0):
        return torch.device("privateuseone", int(index))

    def device_name(self, index=0):
        return self.name


def _force_no_accelerators(monkeypatch):
    import autogamer.learn.device as device_mod

    monkeypatch.setattr(device_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_mod, "_mps_available", lambda: False)
    monkeypatch.setattr(device_mod, "_xpu_available", lambda: False)
    monkeypatch.setattr(device_mod, "_load_directml", lambda: None)
    monkeypatch.delenv("AUTOGAMER_DEVICE", raising=False)


def test_resolve_cpu_unknown_and_env(monkeypatch):
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("CPU") == torch.device("cpu")
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("not-a-device")
    monkeypatch.setenv("AUTOGAMER_DEVICE", "cpu")
    assert resolve_device(None) == torch.device("cpu")
    assert resolve_device("auto") == torch.device("cpu")


def test_auto_selection_order_and_directml(monkeypatch):
    import autogamer.learn.device as device_mod

    _force_no_accelerators(monkeypatch)
    assert resolve_device("auto") == torch.device("cpu")

    monkeypatch.setattr(device_mod.torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"
    assert device_key(resolve_device("auto")) == "cuda:0"

    monkeypatch.setattr(device_mod.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device_mod, "_mps_available", lambda: True)
    assert resolve_device("auto").type == "mps"

    monkeypatch.setattr(device_mod, "_mps_available", lambda: False)
    monkeypatch.setattr(device_mod, "_xpu_available", lambda: True)
    assert resolve_device("auto").type == "xpu"

    monkeypatch.setattr(device_mod, "_xpu_available", lambda: False)
    fake = _FakeDirectML()
    monkeypatch.setattr(device_mod, "_load_directml", lambda: fake)
    dev = resolve_device("auto")
    assert dev.type == "privateuseone" and dev.index == 0
    assert device_key(dev) == "dml:0"
    assert describe_device(dev) == "dml:0 (AMD Radeon RX 5700 XT)"
    assert resolve_device("dml") == dev
    assert resolve_device("dml:0") == dev
    with pytest.raises(ValueError, match="out of range"):
        resolve_device("dml:2")
    rows = dict((name, (ok, detail)) for name, ok, detail in device_rows())
    assert rows["dml"][0] is True
    assert "AMD Radeon RX 5700 XT" in rows["dml"][1]

    monkeypatch.setattr(device_mod, "_load_directml", lambda: None)
    with pytest.raises(RuntimeError, match="torch-directml is not installed"):
        resolve_device("dml")


def test_training_on_cpu_reports_device_and_keeps_checkpoints_portable():
    compiled = compile_rules(BUILTINS["tic_tac_toe"])
    res = train(
        compiled,
        TrainingConfig(
            rounds=2,
            games_per_round=8,
            updates_per_round=2,
            seed=0,
            device="cpu",
        ),
    )
    assert res.device == "cpu"
    assert res.config["device"] == "cpu"
    assert all(t.device.type == "cpu" for t in res.checkpoints[-1].values())
    model = res.load_checkpoint(0)
    assert model_device(model) == torch.device("cpu")
    assert res.final_model().config["in_channels"] == 5


def test_eval_records_device_and_cache_fingerprint_includes_it(tmp_path):
    cfg = EvalConfig(
        fidelity="proxy",
        rounds=2,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        use_solver=False,
        playouts=4,
        device="cpu",
        train_overrides={"games_per_round": 8, "updates_per_round": 2},
    )
    rec = evaluate_program(BUILTINS["tic_tac_toe"], cfg)
    assert rec["valid"] is True
    assert rec["config"]["device"] == "cpu"
    assert rec["training"]["device"] == "cpu"
    assert config_fingerprint(proxy_config(device="cpu")) != config_fingerprint(
        proxy_config(device="dml")
    )


def test_devices_cli_and_explicit_device_validation(capsys):
    assert main(["devices"]) == 0
    out = capsys.readouterr().out
    assert "cpu" in out and "dml" in out and "auto ->" in out
    assert main(["devices", "cpu"]) == 0
    assert "requested -> cpu" in capsys.readouterr().out
    assert main(["devices", "not-a-device"]) == 1
    assert "device error" in capsys.readouterr().err
    assert main(["devices", "cuda"]) == (1 if not torch.cuda.is_available() else 0)
    capsys.readouterr()

    rc = main(["eval", "tic_tac_toe", "--device", "not-a-device", "--rounds", "1", "--seeds", "1"])
    assert rc == 1
    assert "device error" in capsys.readouterr().err


def test_model_capacity_flags_parse_and_override_profiles():
    parser = build_parser()
    ns = parser.parse_args(
        [
            "eval",
            "tic_tac_toe",
            "--channels",
            "64",
            "--emb",
            "64",
            "--hidden",
            "128",
            "--qk-dim",
            "32",
        ]
    )
    cfg = proxy_config()
    _apply_model_options(cfg, ns)
    assert cfg.train_overrides["channels"] == 64
    assert cfg.train_overrides["emb"] == 64
    assert cfg.train_overrides["hidden"] == 128
    assert cfg.train_overrides["qk_dim"] == 32

    # verify profile already has model dimensions; flags replace only what is given
    vns = parser.parse_args(["verify", "some-run", "--channels", "96"])
    from autogamer.eval.evaluate import verify_config

    vcfg = verify_config()
    _apply_model_options(vcfg, vns)
    assert vcfg.train_overrides["channels"] == 96
    assert vcfg.train_overrides["emb"] == 48
    assert vcfg.train_overrides["hidden"] == 96
    assert vcfg.train_overrides["qk_dim"] == 24

    for argv in (["benchmark", "--channels", "64"], ["search", "--channels", "64"]):
        parsed = parser.parse_args(argv)
        assert parsed.channels == 64
    with pytest.raises(SystemExit):
        parser.parse_args(["eval", "tic_tac_toe", "--channels", "0"])


def test_eval_cli_model_capacity_flags_reach_checkpoint(tmp_path, capsys):
    out = str(tmp_path / "eval-out")
    rc = main(
        [
            "eval",
            "tic_tac_toe",
            "--fidelity",
            "proxy",
            "--rounds",
            "2",
            "--seeds",
            "1",
            "--games",
            "2",
            "--no-solver",
            "--device",
            "cpu",
            "--channels",
            "24",
            "--emb",
            "24",
            "--hidden",
            "48",
            "--qk-dim",
            "12",
            "--out",
            out,
            "--json",
        ]
    )
    assert rc == 0
    rec = json.loads(capsys.readouterr().out)
    overrides = rec["training"]["train_overrides"]
    assert overrides["channels"] == 24
    assert overrides["emb"] == 24
    assert overrides["hidden"] == 48
    assert overrides["qk_dim"] == 12
    h = rec["program_hash"]
    ckpt = torch.load(
        os.path.join(out, "models", f"{h}_s0.pt"),
        map_location="cpu",
        weights_only=False,
    )
    cfg = ckpt["model_config"]
    assert cfg["channels"] == 24
    assert cfg["emb"] == 24
    assert cfg["hidden"] == 48
    assert cfg["qk_dim"] == 12
