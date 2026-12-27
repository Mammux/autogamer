"""Batched arena matches between agents."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from autogamer.engine.game import (
    DRAW,
    ONGOING,
    CompiledRules,
    initial_state,
    legal_actions,
    step,
)
from autogamer.learn.device import model_device
from autogamer.learn.features import batch_features
from autogamer.learn.mcts import root_policy, run_mcts
from autogamer.learn.model import PolicyValueNet


class RandomAgent:
    name = "random"

    def choose(
        self, compiled: CompiledRules, states, rng: np.random.Generator, greedy: bool = True, return_logits: bool = False
    ):
        acts = []
        for st in states:
            legal = legal_actions(compiled, st)
            acts.append(legal[int(rng.integers(len(legal)))])
        return np.asarray(acts, dtype=np.int64), None, None


class GreedyAgent:
    """Immediate win if available, otherwise a uniformly random legal move."""

    name = "greedy"

    def choose(
        self, compiled: CompiledRules, states, rng: np.random.Generator, greedy: bool = True, return_logits: bool = False
    ):
        acts = []
        for st in states:
            legal = legal_actions(compiled, st)
            wins = []
            for a in legal:
                if step(compiled, st, a).result == st.turn:
                    wins.append(a)
            pool = wins if wins else legal
            acts.append(pool[int(rng.integers(len(pool)))])
        return np.asarray(acts, dtype=np.int64), None, None


class NeuralAgent:
    def __init__(self, model: PolicyValueNet, name: str = "neural"):
        self.model = model
        self.model.eval()
        self.name = name

    def choose(
        self,
        compiled: CompiledRules,
        states,
        rng: np.random.Generator,
        greedy: bool = True,
        return_logits: bool = False,
    ):
        x_np, s_np = batch_features(compiled, states)
        n = len(states)
        mask_np = np.zeros((n, compiled.action_space), dtype=bool)
        for i, st in enumerate(states):
            mask_np[i, legal_actions(compiled, st)] = True
        dev = model_device(self.model)
        with torch.no_grad():
            logits, values = self.model(
                torch.from_numpy(x_np).to(dev), torch.from_numpy(s_np).to(dev)
            )
            masked = logits.masked_fill(~torch.from_numpy(mask_np).to(dev), -1e9)
            if greedy:
                actions = masked.argmax(dim=1)
            else:
                probs = torch.softmax(masked, dim=1)
                actions = torch.multinomial(probs, 1).squeeze(1)
        acts_np = actions.cpu().numpy().astype(np.int64)
        vals_np = values.cpu().numpy().astype(np.float32)
        logits_np = masked.cpu().numpy() if return_logits else None
        return acts_np, vals_np, logits_np


class MCTSAgent:
    """Batched PUCT policy/value agent used for search-assisted evaluation."""

    def __init__(
        self,
        model: PolicyValueNet,
        sims: int = 16,
        c_puct: float = 1.5,
        name: str = "mcts",
        track_policy_diff: bool = False,
    ):
        if int(sims) < 1:
            raise ValueError("MCTSAgent requires sims >= 1")
        self.model = model
        self.model.eval()
        self.sims = int(sims)
        self.c_puct = float(c_puct)
        self.name = name
        self.track_policy_diff = bool(track_policy_diff)
        self.decisions = 0
        self.decision_changes = 0

    def choose(
        self,
        compiled: CompiledRules,
        states,
        rng: np.random.Generator,
        greedy: bool = True,
        return_logits: bool = False,
    ):
        states = list(states)
        roots = run_mcts(
            compiled,
            self.model,
            states,
            sims=self.sims,
            rng=rng,
            c_puct=self.c_puct,
        )
        raw_actions = None
        if self.track_policy_diff:
            x_np, s_np = batch_features(compiled, states)
            mask_np = np.zeros((len(states), compiled.action_space), dtype=bool)
            for i, st in enumerate(states):
                mask_np[i, legal_actions(compiled, st)] = True
            dev = model_device(self.model)
            with torch.no_grad():
                logits, _ = self.model(
                    torch.from_numpy(x_np).to(dev), torch.from_numpy(s_np).to(dev)
                )
                masked = logits.masked_fill(~torch.from_numpy(mask_np).to(dev), -1e9)
            raw_actions = masked.argmax(dim=1).cpu().numpy()
        acts: list[int] = []
        vals: list[float] = []
        policies = np.zeros((len(states), compiled.action_space), dtype=np.float32)
        for i, root in enumerate(roots):
            legal, probs = root_policy(root)
            if legal.size == 0:
                legal_list = legal_actions(compiled, root.state)
                if not legal_list:
                    raise ValueError("MCTSAgent received a state with no legal actions")
                action = int(legal_list[int(rng.integers(len(legal_list)))])
                val = 0.0
            else:
                if greedy:
                    action = int(legal[int(np.argmax(probs))])
                else:
                    weights = np.power(probs.astype(np.float64), 1.0)
                    total = float(weights.sum())
                    if not np.isfinite(total) or total <= 0.0:
                        action = int(legal[int(rng.integers(len(legal)))])
                    else:
                        weights /= total
                        action = int(rng.choice(legal, p=weights))
                policies[i, legal] = probs
                val = (
                    float(root.value_sum / root.visits)
                    if root.visits > 0
                    else 0.0
                )
                if raw_actions is not None:
                    self.decisions += 1
                    if int(raw_actions[i]) != action:
                        self.decision_changes += 1
            acts.append(action)
            vals.append(val)
        return (
            np.asarray(acts, dtype=np.int64),
            np.asarray(vals, dtype=np.float32),
            policies if return_logits else None,
        )


def _is_neural(agent) -> bool:
    return isinstance(agent, NeuralAgent)


def play_games(
    compiled: CompiledRules,
    agent_a,
    agent_b,
    n_games: int,
    seed: int = 0,
    opening_plies_max: int = 2,
    greedy: bool = True,
    collect_values: bool = False,
    collect_games: bool = False,
) -> dict[str, Any]:
    """Play n_games with alternating seat assignment and random openings.

    Returns results from A's perspective plus P0/P1 tallies.  A controls P0 in
    even-indexed games and P1 in odd-indexed games.
    """
    rng = np.random.default_rng(seed)
    states = [initial_state(compiled) for _ in range(n_games)]
    seat_a = [0 if g % 2 == 0 else 1 for g in range(n_games)]
    traces: list[list[float]] = [[] for _ in range(n_games)]
    records: list[dict[str, Any]] = []
    moves: list[list[int]] = [[] for _ in range(n_games)]

    # random opening plies
    for g in range(n_games):
        st = states[g]
        k = int(rng.integers(0, opening_plies_max + 1))
        for _ in range(k):
            if st.result != ONGOING:
                break
            legal = legal_actions(compiled, st)
            a = legal[int(rng.integers(len(legal)))]
            moves[g].append(a)
            st = step(compiled, st, a)
        states[g] = st

    active = [g for g in range(n_games) if states[g].result == ONGOING]
    while active:
        if agent_a is agent_b:
            groups = [("same", active)]
        else:
            ga, gb = [], []
            for g in active:
                turn = states[g].turn
                controller_is_a = turn == seat_a[g]
                (ga if controller_is_a else gb).append(g)
            groups = []
            if ga:
                groups.append(("a", ga))
            if gb:
                groups.append(("b", gb))
        for which, games in groups:
            agent = agent_a if which in ("a", "same") else agent_b
            game_states = [states[g] for g in games]
            rlogits = False
            acts, vals, _ = agent.choose(compiled, game_states, rng, greedy=greedy, return_logits=rlogits)
            for i, g in enumerate(games):
                a = int(acts[i])
                moves[g].append(a)
                if collect_values and vals is not None:
                    v = float(vals[i])
                    traces[g].append(v if states[g].turn == 0 else -v)
        for g in active:
            states[g] = step(compiled, states[g], moves[g][-1])
        active = [g for g in active if states[g].result == ONGOING]

    a_wins = b_wins = draws = 0
    p0_wins = p1_wins = 0
    for g in range(n_games):
        res = states[g].result
        if res == DRAW or res == ONGOING:
            draws += 1
        else:
            if res == 0:
                p0_wins += 1
            else:
                p1_wins += 1
            if res == seat_a[g]:
                a_wins += 1
            else:
                b_wins += 1
        if collect_games:
            records.append(
                {
                    "actions": list(moves[g]),
                    "result": int(res),
                    "seat_a": int(seat_a[g]),
                    "length": len(moves[g]),
                }
            )
    out: dict[str, Any] = {
        "games": n_games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "p0_wins": p0_wins,
        "p1_wins": p1_wins,
    }
    if collect_values:
        out["values"] = [t for t in traces if t]
    if collect_games:
        out["records"] = records
    return out
