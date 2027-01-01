import numpy as np
import torch

from autogamer.engine import compile_rules, initial_state
from autogamer.eval.arena import GreedyAgent, NeuralAgent, RandomAgent, play_games
from autogamer.learn import PolicyValueNet, TrainingConfig, batch_features, feature_shapes, train
from autogamer.learn.features import CONTEXT_DIM, rule_context_features
from autogamer.rules import BUILTINS, build_program, move_pattern, piece_def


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
    assert s.shape == (1, 3 + CONTEXT_DIM)
    assert feature_shapes(c)[1] == 3 + CONTEXT_DIM
    # own stones channel is empty for P1, opponent has the center
    assert x[0, 0].sum() == 0
    assert x[0, 1, 1, 1] == 1
    assert x[0, 4].sum() == 0  # O (player 1) to move -> seat plane is all zeros
    assert s[0, 0] == 0 and s[0, 1] == 1 / 9
    assert s[0, 3 + 7 + 0] == 1.0  # line objective context bit


def test_piece_features_and_model_channels():

    c = compile_rules(BUILTINS["simple_chess"])
    assert c.feature_channels == 15 and len(c.piece_ids) == 6
    st = initial_state(c)
    x, s = batch_features(c, [st])
    assert x.shape == (1, 15, 8, 8)
    assert s.shape == (1, 3 + CONTEXT_DIM)
    idx = {pid: i for i, pid in enumerate(c.piece_ids)}
    # X to move: own planes at 2*t, opponent planes at 2*t+1
    assert x[0, 2 * idx["P"], :].sum() == 8
    assert x[0, 2 * idx["P"] + 1, :].sum() == 8
    assert x[0, 2 * idx["K"], :].sum() == 1
    assert x[0, 12, :].sum() == 0  # blocked
    assert x[0, 13, :].sum() == 64 - 32  # empty squares
    assert x[0, 14, :].sum() == 64  # seat plane (X to move)

    model = PolicyValueNet(8, 8, in_channels=c.feature_channels, channels=8, emb=8, hidden=16, qk_dim=4)
    q, v = model(torch.zeros(2, 15, 8, 8), torch.zeros(2, 3))
    assert q.shape == (2, c.action_space) and v.shape == (2,)


def test_blocked_grid_cache_does_not_use_reused_object_ids():
    from autogamer.learn import features

    features._BLOCKED_CACHE.clear()
    prog = build_program(
        width=3,
        height=4,
        blocked=(0,),
        win_type="line",
        k=3,
        directions=("h", "v"),
        mode="place",
        max_turns=24,
    )
    c = compile_rules(prog)
    # Simulate a stale entry left behind by a freed CompiledRules whose id was
    # reused: the buggy id(compiled) cache returned this wrong-shaped grid.
    features._BLOCKED_CACHE[id(c)] = np.zeros((3, 4), dtype=np.float32)
    x, _ = batch_features(c, [initial_state(c)])
    assert x.shape == (1, 5, 4, 3)
    # A same-shaped but wrong blocked mask under a reused id must be ignored too.
    features._BLOCKED_CACHE[id(c)] = np.ones((4, 3), dtype=np.float32)
    x2, _ = batch_features(c, [initial_state(c)])
    assert x2.shape == (1, 5, 4, 3)
    assert float(x2[0, 2].sum()) == 1.0
    assert float(x2[0, 2, 0, 0]) == 1.0


def test_rule_context_features_condition_the_network():
    ttt = compile_rules(BUILTINS["tic_tac_toe"])
    chess = compile_rules(BUILTINS["simple_chess"])
    c1 = rule_context_features(ttt)
    c2 = rule_context_features(chess)
    assert c1.shape == (CONTEXT_DIM,)
    assert c1[0] == 0.0 and c2[0] == 1.0
    assert c1[7 + 0] == 1.0  # line
    assert c2[7 + 3] == 1.0  # royal
    assert not np.array_equal(c1, c2)

    model = PolicyValueNet(3, 3, scalar_dim=3 + CONTEXT_DIM, channels=8, emb=8, hidden=16, qk_dim=4)
    x = torch.zeros(2, 5, 3, 3)
    s1 = torch.zeros(2, 3 + CONTEXT_DIM)
    s2 = torch.cat([torch.zeros(2, 3), torch.ones(2, CONTEXT_DIM)], dim=1)
    q1, v1 = model(x, s1)
    q2, v2 = model(x, s2)
    assert not torch.allclose(q1, q2)
    assert not torch.allclose(v1, v2)


def test_training_smoke_on_piece_ruleset():

    rs = build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        repetition_limit=None,
        pieces=(
            piece_def("K", (move_pattern(steps=((1, 0), (-1, 0), (0, 1), (0, -1))),), royal=True),
            piece_def("P", (move_pattern(steps=((0, -1),), capture="empty", relative=True),), royal=False),
        ),
        initial_pieces=((0, 0, "K"), (0, 4, "P"), (1, 15, "K"), (1, 11, "P")),
        max_turns=16,
    )
    c = compile_rules(rs)
    cfg = TrainingConfig(
        rounds=2, games_per_round=8, updates_per_round=2, seed=0,
        channels=8, emb=8, hidden=16, qk_dim=4,
    )
    res = train(c, cfg)
    assert len(res.checkpoints) == 2
    assert res.model_config["in_channels"] == 2 * len(rs["setup"]["pieces"]) + 3
    m = res.final_model()
    a, b = RandomAgent(), NeuralAgent(m)
    r = play_games(c, a, b, 4, seed=0)
    assert r["games"] == 4 and r["a_wins"] + r["b_wins"] + r["draws"] == 4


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
    rs = build_program(width=3, height=3, k=3, mode="place", pie_rule=True, max_turns=18)
    c = compile_rules(rs)
    res = play_games(c, RandomAgent(), GreedyAgent(), 20, seed=0, collect_games=True)
    assert len(res["records"]) == 20
    assert sum(1 for r in res["records"] if c.swap_action in r["actions"]) >= 0


def test_numpy_backend_imports_cleanly():
    import autogamer.learn as learn

    assert learn.default_model_config(3, 3)["width"] == 3
