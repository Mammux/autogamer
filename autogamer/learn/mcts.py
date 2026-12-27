"""Batched PUCT Monte-Carlo tree search over canonical rule programs.

The search is intentionally small and generic: it uses the compiled engine's
``legal_actions``/``step`` transition functions and a policy/value network's
policy logits and scalar value.  Multiple independent roots are simulated in
lock-step so leaf evaluations are batched into one network call per simulation,
which keeps CPU self-play practical for tiny games.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from autogamer.engine.game import (
    DRAW,
    ONGOING,
    CompiledRules,
    State,
    legal_actions,
    step,
)
from .device import model_device
from .features import batch_features


class MCTSNode:
    __slots__ = (
        "state",
        "children",
        "visits",
        "value_sum",
        "expanded",
        "terminal",
        "legal",
        "priors",
    )

    def __init__(self, state: State):
        self.state = state
        self.children: dict[int, "MCTSNode"] = {}
        self.visits = 0
        self.value_sum = 0.0
        self.expanded = False
        self.terminal = state.result != ONGOING
        self.legal: list[int] = []
        self.priors: dict[int, float] = {}


def _terminal_value(state: State) -> float:
    """Terminal utility from the perspective of the player to move at ``state``."""
    if state.result == DRAW or state.result == ONGOING:
        return 0.0
    return 1.0 if state.result == state.turn else -1.0


def _masked_priors(logits: np.ndarray, legal: list[int]) -> dict[int, float]:
    if not legal:
        return {}
    values = np.asarray(logits[legal], dtype=np.float64)
    values = values - np.max(values)
    exps = np.exp(values)
    total = float(exps.sum())
    if not np.isfinite(total) or total <= 0.0:
        p = 1.0 / len(legal)
        return {int(a): p for a in legal}
    return {int(a): float(e / total) for a, e in zip(legal, exps)}


def _expand(
    compiled: CompiledRules,
    node: MCTSNode,
    logits: np.ndarray,
    rng: np.random.Generator | None = None,
    dirichlet_alpha: float = 0.0,
    dirichlet_eps: float = 0.0,
) -> None:
    legal = list(legal_actions(compiled, node.state))
    node.legal = [int(a) for a in legal]
    node.priors = _masked_priors(logits, node.legal)
    node.expanded = True
    if (
        rng is not None
        and node.legal
        and dirichlet_alpha > 0.0
        and dirichlet_eps > 0.0
    ):
        noise = rng.dirichlet(np.full(len(node.legal), float(dirichlet_alpha)))
        eps = float(dirichlet_eps)
        for a, n in zip(node.legal, noise):
            node.priors[a] = (1.0 - eps) * node.priors[a] + eps * float(n)


def _select_edge(
    node: MCTSNode, c_puct: float
) -> int:
    """Pick the PUCT-best legal action at an expanded non-terminal node."""
    sqrt_n = math.sqrt(max(1, node.visits))
    best_action = node.legal[0]
    best_score = -math.inf
    for a in node.legal:
        child = node.children.get(a)
        if child is not None and child.visits > 0:
            # Child statistics are from the opponent's perspective; negate them.
            q = -(child.value_sum / child.visits)
            n = child.visits
        else:
            q = 0.0
            n = 0
        score = q + c_puct * node.priors.get(a, 0.0) * sqrt_n / (1 + n)
        if score > best_score:
            best_score = score
            best_action = a
    return best_action


def run_mcts(
    compiled: CompiledRules,
    model: Any,
    states: list[State],
    sims: int,
    rng: np.random.Generator,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.0,
    dirichlet_eps: float = 0.0,
) -> list[MCTSNode]:
    """Run ``sims`` PUCT simulations from each root state in lock-step.

    The returned roots have expanded priors and child visit counts.  Terminal
    roots are returned untouched (no legal actions).  Root priors receive
    optional Dirichlet noise; expansion noise is applied only at the root as in
    AlphaZero.
    """
    sims = int(sims)
    if sims < 1:
        raise ValueError("MCTS requires at least one simulation")
    roots = [MCTSNode(st) for st in states]
    active_roots = [i for i, root in enumerate(roots) if not root.terminal]
    if not active_roots:
        return roots

    model.eval()
    dev = model_device(model)
    x, s = batch_features(compiled, [roots[i].state for i in active_roots])
    with torch.no_grad():
        logits, _values = model(
            torch.from_numpy(x).to(dev), torch.from_numpy(s).to(dev)
        )
    logits_np = logits.cpu().numpy()
    for k, i in enumerate(active_roots):
        _expand(
            compiled,
            roots[i],
            logits_np[k],
            rng=rng,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_eps=dirichlet_eps,
        )

    for _ in range(sims):
        leaves: list[tuple[int, MCTSNode, list[tuple[MCTSNode, int]]]] = []
        for root_idx, root in enumerate(roots):
            if root.terminal or not root.legal:
                continue
            node = root
            path: list[tuple[MCTSNode, int]] = []
            while not node.terminal and node.expanded and node.legal:
                action = _select_edge(node, c_puct)
                path.append((node, action))
                child = node.children.get(action)
                if child is None:
                    child = MCTSNode(step(compiled, node.state, action))
                    node.children[action] = child
                    node = child
                    break
                node = child
            leaves.append((root_idx, node, path))

        pending = [
            item
            for item in leaves
            if not item[1].terminal and not item[1].expanded
        ]
        leaf_values: dict[int, float] = {}
        if pending:
            leaf_states = [item[1].state for item in pending]
            px, ps = batch_features(compiled, leaf_states)
            with torch.no_grad():
                plogits, pvalues = model(
                    torch.from_numpy(px).to(dev), torch.from_numpy(ps).to(dev)
                )
            plogits_np = plogits.cpu().numpy()
            pvalues_np = pvalues.cpu().numpy()
            for k, (root_idx, leaf, _path) in enumerate(pending):
                _expand(compiled, leaf, plogits_np[k])
                leaf_values[root_idx] = float(pvalues_np[k])

        for root_idx, leaf, path in leaves:
            if leaf.terminal:
                value = _terminal_value(leaf.state)
            elif leaf.expanded:
                value = leaf_values.get(root_idx, 0.0)
            else:
                value = 0.0
            leaf.visits += 1
            leaf.value_sum += value
            v = value
            for parent, _action in reversed(path):
                v = -v
                parent.visits += 1
                parent.value_sum += v
    return roots


def search(
    compiled: CompiledRules,
    model: Any,
    state: State,
    sims: int,
    rng: np.random.Generator,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.0,
    dirichlet_eps: float = 0.0,
) -> MCTSNode:
    """Convenience wrapper for a single root."""
    return run_mcts(
        compiled,
        model,
        [state],
        sims,
        rng,
        c_puct=c_puct,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_eps=dirichlet_eps,
    )[0]


def root_policy(root: MCTSNode) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(legal_actions, visit_count_policy)`` arrays for a root."""
    legal = np.asarray(root.legal, dtype=np.int32)
    if legal.size == 0:
        return legal, np.zeros(0, dtype=np.float32)
    counts = np.empty(len(root.legal), dtype=np.float64)
    for i, a in enumerate(root.legal):
        child = root.children.get(int(a))
        counts[i] = float(child.visits) if child is not None else 0.0
    total = float(counts.sum())
    if total <= 0.0:
        priors = np.array(
            [max(0.0, float(root.priors.get(int(a), 0.0))) for a in root.legal],
            dtype=np.float64,
        )
        total = float(priors.sum())
        if total <= 0.0:
            priors = np.full(len(root.legal), 1.0 / len(root.legal), dtype=np.float64)
        else:
            priors = priors / total
        return legal, priors.astype(np.float32)
    return legal, (counts / total).astype(np.float32)


def select_root_action(
    root: MCTSNode,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """Sample/select an action from a searched root by visit count."""
    legal, probs = root_policy(root)
    if legal.size == 0:
        raise ValueError("cannot select an action from a terminal root")
    if temperature <= 0.0:
        return int(legal[int(np.argmax(probs))])
    weights = np.power(probs.astype(np.float64), 1.0 / float(temperature))
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return int(legal[int(rng.integers(len(legal)))])
    weights /= total
    return int(rng.choice(legal, p=weights))


__all__ = [
    "MCTSNode",
    "root_policy",
    "run_mcts",
    "search",
    "select_root_action",
]
