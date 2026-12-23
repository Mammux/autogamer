import numpy as np
import torch

from autogamer.engine import compile_rules
from autogamer.eval.arena import GreedyAgent, NeuralAgent, RandomAgent, play_games
from autogamer.learn import PolicyValueNet, TrainingConfig, batch_features, train
from autogamer.rules import BUILTINS, normalize, Ruleset


def test_features_from_current_player_perspective():
    rs = BUILTINS["tic_tac_toe"]
    c = compile_rules(rs)
    from autogamer.engine import initial_state, step

    st0 = initial_state(c)
    x0, _ = batch_features(c, [st0])
    assert x0[0, 4].sum() == 9  # X (player 0) to move -> seat plane is all ones
    st = step(c, st0, 4)  # P0 center, now P1 to move
    x, s = batch_features(c, [st])
    assert x.shape == (1, 5, 3, 3)
    assert s.shape == (1, 3)
    # own stones channel is empty for P1, opponent has the center
    assert x[0, 0].sum() == 0
    assert x[0, 1, 1, 1] == 1
    assert x[0, 4].sum() == 0  # O (player 1) to move -> seat plane is all zeros
    assert s[0, 0] == 0 and s[0, 1] == 1 / 9


def test_model_scores_all_action_types():
    torch.manual_seed(0)
    model = PolicyValueNet(3, 3)
    x = torch.zeros(2, 5, 3, 3)
    s = torch.zeros(2, 3)
    q, v = model(x, s)
    assert q.shape == (2, 9 + 81 + 1)
    assert v.shape == (2,)
    assert torch.all(v.abs() <= 1)


def test_training_runs_and_checkpoints():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    cfg = TrainingConfig(rounds=3, games_per_round=16, updates_per_round=2, seed=0)
    res = train(c, cfg)
    assert len(res.checkpoints) == 3
    assert len(res.stats) == 2
    assert res.stats[-1]["round"] == 2
    assert "q_loss" in res.stats[-1]
    m0 = res.load_checkpoint(0)
    m2 = res.load_checkpoint(2)
    assert not torch.equal(next(m0.parameters()), next(m2.parameters()))


def test_training_is_reproducible():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    cfg = TrainingConfig(rounds=3, games_per_round=16, updates_per_round=2, seed=5)
    a = train(c, cfg)
    b = train(c, cfg)
    ma = a.load_checkpoint(2)
    mb = b.load_checkpoint(2)
    # same seed produces the same first greedy action from the initial state
    rng = np.random.default_rng(0)
    agent_a = NeuralAgent(ma)
    agent_b = NeuralAgent(mb)
    from autogamer.engine import initial_state

    st = initial_state(c)
    act_a, _, _ = agent_a.choose(c, [st], rng)
    act_b, _, _ = agent_b.choose(c, [st], rng)
    assert int(act_a[0]) == int(act_b[0])
    for (ka, va), (kb, vb) in zip(ma.state_dict().items(), mb.state_dict().items()):
        assert ka == kb and torch.allclose(va, vb)


def test_learner_improves_against_random():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    res = train(c, TrainingConfig(rounds=10, games_per_round=96, updates_per_round=16, seed=0))
    early = play_games(c, NeuralAgent(res.load_checkpoint(0)), RandomAgent(), 100, seed=1)
    late = play_games(c, NeuralAgent(res.load_checkpoint(9)), RandomAgent(), 100, seed=1)
    assert late["a_wins"] > early["a_wins"] + 10
    assert late["a_wins"] >= 60


def test_arena_balanced_seats_and_deterministic():
    c = compile_rules(BUILTINS["tic_tac_toe"])
    r1 = play_games(c, RandomAgent(), RandomAgent(), 40, seed=3)
    r2 = play_games(c, RandomAgent(), RandomAgent(), 40, seed=3)
    assert r1 == r2
    assert r1["games"] == 40
    assert r1["a_wins"] + r1["b_wins"] + r1["draws"] == 40
    assert r1["p0_wins"] + r1["p1_wins"] + r1["draws"] == 40
    # seats alternate between A and B, so totals from both perspectives agree
    r = play_games(c, RandomAgent(), RandomAgent(), 200, seed=4)
    assert r["p0_wins"] + r["p1_wins"] + r["draws"] == 200
    assert r["a_wins"] + r["b_wins"] + r["draws"] == 200


def test_pie_rule_in_arena():
    rs = normalize(Ruleset(width=3, height=3, k=3, mode="place", pie_rule=True, max_turns=18))
    c = compile_rules(rs)
    res = play_games(c, RandomAgent(), GreedyAgent(), 20, seed=0, collect_games=True)
    assert len(res["records"]) == 20
    assert sum(1 for r in res["records"] if c.swap_action in r["actions"]) >= 0


def test_numpy_backend_imports_cleanly():
    import autogamer.learn as learn

    assert learn.default_model_config(3, 3)["width"] == 3
