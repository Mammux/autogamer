import numpy as np
import pytest
import torch

from autogamer.engine import compile_rules, initial_state, legal_actions, step
from autogamer.eval.arena import MCTSAgent
from autogamer.eval.evaluate import EvalConfig, evaluate_program
from autogamer.learn import PolicyValueNet, TrainingConfig, feature_shapes, train
from autogamer.learn.mcts import root_policy, run_mcts, search, select_root_action
from autogamer.rules import BUILTINS


def _tiny_model(compiled):
    return PolicyValueNet(
        compiled.w,
        compiled.h,
        in_channels=compiled.feature_channels,
        scalar_dim=feature_shapes(compiled)[1],
        channels=8,
        emb=8,
        hidden=16,
        qk_dim=4,
    )


def _uniform_model(compiled):
    model = _tiny_model(compiled)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    return model


def test_mcts_backs_up_immediate_win_for_either_player():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    model = _uniform_model(c)

    # X (player 0) has 6 and 7; 8 completes the line.  It is not the first legal action.
    st = initial_state(c)
    for a in (6, 0, 7, 3):
        st = step(c, st, a)
    root = search(c, model, st, sims=24, rng=np.random.default_rng(0), c_puct=1.5)
    legal, probs = root_policy(root)
    assert legal.tolist() == legal_actions(c, st)
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert int(legal[int(np.argmax(probs))]) == 8

    # O (player 1) to move with 6 and 7; 8 completes O's line.
    st2 = initial_state(c)
    for a in (0, 6, 4, 7, 2):
        st2 = step(c, st2, a)
    assert st2.turn == 1
    root2 = search(c, model, st2, sims=24, rng=np.random.default_rng(1), c_puct=1.5)
    legal2, probs2 = root_policy(root2)
    assert int(legal2[int(np.argmax(probs2))]) == 8


def test_mcts_batched_roots_dirichlet_and_temperature():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    model = _uniform_model(c)
    states = [initial_state(c), step(c, initial_state(c), 4)]
    rng = np.random.default_rng(7)
    roots = run_mcts(
        c,
        model,
        states,
        sims=12,
        rng=rng,
        c_puct=1.5,
        dirichlet_alpha=0.3,
        dirichlet_eps=0.25,
    )
    assert len(roots) == 2
    for root in roots:
        legal, probs = root_policy(root)
        assert set(legal.tolist()) <= set(legal_actions(c, root.state))
        assert np.all(probs >= 0.0)
        assert abs(float(probs.sum()) - 1.0) < 1e-5
        chosen = select_root_action(root, 1.0, rng)
        assert chosen in set(legal.tolist())
        greedy = select_root_action(root, 0.0, rng)
        assert greedy in set(legal.tolist())
        assert root.visits == 12


def test_mcts_smoke_on_piece_and_go_programs():
    for name in ("simple_chess", "mini_go_7x7"):
        c = compile_rules(BUILTINS[name])
        model = _tiny_model(c)
        st = initial_state(c)
        root = search(c, model, st, sims=2, rng=np.random.default_rng(0))
        legal, probs = root_policy(root)
        assert legal.size > 0
        assert set(legal.tolist()) == set(legal_actions(c, st))
        assert abs(float(probs.sum()) - 1.0) < 1e-5


def test_alphazero_training_smoke_is_reproducible():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    cfg = TrainingConfig(
        algorithm="alphazero",
        rounds=3,
        games_per_round=4,
        updates_per_round=2,
        search_sims=2,
        temperature_moves=1,
        seed=3,
        channels=8,
        emb=8,
        hidden=16,
        qk_dim=4,
    )
    res = train(c, cfg)
    assert len(res.checkpoints) == 3
    assert len(res.stats) == 2
    assert res.config["algorithm"] == "alphazero"
    last = res.stats[-1]
    assert last["algorithm"] == "alphazero"
    assert "policy_loss" in last and "value_loss" in last
    assert last["transitions"] > 0

    res2 = train(c, cfg)
    for a, b in zip(
        res.final_model().state_dict().values(),
        res2.final_model().state_dict().values(),
    ):
        assert torch.allclose(a, b)


def test_alphazero_training_rejects_bad_configs():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    with pytest.raises(ValueError):
        train(c, TrainingConfig(algorithm="bogus", rounds=1))
    with pytest.raises(ValueError):
        train(c, TrainingConfig(algorithm="alphazero", rounds=1, search_sims=0))


def test_evaluate_program_with_alphazero_overrides():
    cfg = EvalConfig(
        fidelity="test",
        rounds=3,
        seeds=1,
        games_anchor=4,
        games_ladder=4,
        games_gap=4,
        games_strong=4,
        use_solver=False,
        playouts=4,
        train_overrides={
            "algorithm": "alphazero",
            "games_per_round": 4,
            "updates_per_round": 2,
            "search_sims": 2,
            "temperature_moves": 1,
            "channels": 8,
            "emb": 8,
            "hidden": 16,
            "qk_dim": 4,
        },
    )
    rec = evaluate_program(BUILTINS["tic_tac_toe"], cfg)
    assert rec["valid"] is True
    assert rec["training"]["train_overrides"]["algorithm"] == "alphazero"
    assert "policy_loss" in rec["training"]["final_selfplay"]
    assert 0.0 <= rec["score"] <= 1.0


def test_mcts_agent_tactical_move_and_policy_diff():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    model = _uniform_model(c)
    st = initial_state(c)
    for a in (6, 0, 7, 3):
        st = step(c, st, a)
    agent = MCTSAgent(model, sims=24, track_policy_diff=True)
    acts, vals, pol = agent.choose(
        c, [st, initial_state(c)], np.random.default_rng(0), greedy=True, return_logits=True
    )
    assert int(acts[0]) == 8
    assert len(vals) == 2
    assert pol.shape == (2, c.action_space)
    assert pol[0, 8] > 0.0
    assert pol.sum(axis=1).max() <= 1.0 + 1e-5
    assert agent.decisions == 2
    assert 0 <= agent.decision_changes <= 2


def test_search_eval_planning_criterion_present():
    cfg = EvalConfig(
        fidelity="test",
        rounds=3,
        seeds=1,
        games_anchor=2,
        games_ladder=2,
        games_gap=2,
        games_strong=2,
        use_solver=False,
        playouts=4,
        search_eval_sims=2,
        search_eval_games=2,
        train_overrides={
            "games_per_round": 4,
            "updates_per_round": 2,
            "channels": 8,
            "emb": 8,
            "hidden": 16,
            "qk_dim": 4,
        },
    )
    rec = evaluate_program(BUILTINS["tic_tac_toe"], cfg)
    assert "planning" in rec["criteria"]
    sv = rec["descriptors"]["search_verification"]
    assert sv["sims"] == 2
    assert "opening" in sv and "tension" in sv and "lift" in sv
    assert rec["descriptors"]["behavior"]["search"]


def test_cli_eval_accepts_trainer_flags(tmp_path, capsys):
    from autogamer.cli import main

    out = str(tmp_path / "az")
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
            "--trainer",
            "alphazero",
            "--search-sims",
            "2",
            "--eval-search-sims",
            "2",
            "--search-eval-games",
            "1",
            "--out",
            out,
            "--json",
        ]
    )
    assert rc == 0
    import json

    data = json.loads(capsys.readouterr().out)
    assert data["training"]["train_overrides"]["algorithm"] == "alphazero"
    assert data["training"]["train_overrides"]["search_sims"] == 2
    assert data["config"]["search_eval_sims"] == 2
    assert data["config"]["search_eval_games"] == 1
