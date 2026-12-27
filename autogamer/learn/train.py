"""No-search Q-learning and AlphaZero-style PUCT self-play training.

Two trainers share the same policy/value network and checkpoint format:

* ``algorithm="q"`` (default) keeps the fast no-search Q learner: epsilon-greedy
  current-network self-play with mixed random/past opponents, regressing action
  logits on the eventual outcome (or a bounded Q backup).
* ``algorithm="alphazero"`` runs PUCT MCTS from the current policy/value network
  for every self-play move, records visit-count policy targets, and trains the
  policy head with cross-entropy and the value head with outcome MSE.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from autogamer.engine.game import (
    DRAW,
    ONGOING,
    CompiledRules,
    initial_state,
    legal_actions,
    step,
)
from .device import describe_device, model_device, resolve_device
from .features import batch_features, feature_shapes
from .mcts import root_policy, run_mcts, select_root_action
from .model import PolicyValueNet, default_model_config


class _DirectMLAdam(torch.optim.Optimizer):
    """Plain Adam using mul/add ops that DirectML supports.

    PyTorch's Adam calls ``lerp_`` (and the foreach variant), which the DirectML
    backend falls back to CPU for; this equivalent update stays on the device.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        super().__init__(params, {"lr": float(lr), "betas": betas, "eps": float(eps)})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                step_size = lr / bias_correction1
                denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)
                param.addcdiv_(exp_avg, denom, value=-step_size)
        return loss


@dataclass
class TrainingConfig:
    rounds: int = 20
    games_per_round: int = 128
    updates_per_round: int = 24
    batch_size: int = 256
    buffer_size: int = 16384
    lr: float = 1e-3
    gamma: float = 1.0
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    target_sync_every: int = 1
    target_tau: float = 0.05
    bootstrap: bool = False
    value_coef: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "auto"  # auto, cpu, cuda[:N], mps, xpu, dml[:N] (or $AUTOGAMER_DEVICE)
    self_play_frac: float = 0.6
    random_opponent_frac: float = 0.2
    past_opponent_frac: float = 0.2
    # optional model-capacity overrides (None keeps the default per profile)
    channels: int | None = None
    emb: int | None = None
    hidden: int | None = None
    qk_dim: int | None = None
    # trainer selection and AlphaZero-style search settings
    algorithm: str = "q"  # "q" or "alphazero"
    search_sims: int = 8
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    temperature: float = 1.0
    temperature_moves: int = 6
    temperature_final: float = 0.0
    policy_coef: float = 1.0
    az_value_coef: float = 1.0


@dataclass
class TrainingResult:
    model_config: dict[str, Any]
    config: dict[str, Any]
    checkpoints: list[dict[str, torch.Tensor]] = field(default_factory=list)
    stats: list[dict[str, Any]] = field(default_factory=list)
    device: str = ""

    def load_checkpoint(self, index: int, device: Any = None) -> PolicyValueNet:
        model = PolicyValueNet.from_config(self.model_config)
        model.load_state_dict(self.checkpoints[index])
        if device is not None:
            model.to(device)
        model.eval()
        return model

    def final_model(self, device: Any = None) -> PolicyValueNet:
        return self.load_checkpoint(len(self.checkpoints) - 1, device=device)


def _legal_masks(compiled: CompiledRules, states) -> tuple[np.ndarray, list[list[int]]]:
    n = len(states)
    masks = np.zeros((n, compiled.action_space), dtype=bool)
    legal_lists: list[list[int]] = []
    for i, st in enumerate(states):
        acts = legal_actions(compiled, st)
        legal_lists.append(acts)
        masks[i, acts] = True
    return masks, legal_lists


def _epsilon_greedy_actions(
    model: PolicyValueNet,
    x_np: np.ndarray,
    s_np: np.ndarray,
    masks_np: np.ndarray,
    legal_lists: list[list[int]],
    rng: np.random.Generator,
    epsilon: float,
) -> np.ndarray:
    dev = model_device(model)
    with torch.no_grad():
        q, _ = model(torch.from_numpy(x_np).to(dev), torch.from_numpy(s_np).to(dev))
        q = q.masked_fill(~torch.from_numpy(masks_np).to(dev), -1e9)
        greedy = q.argmax(dim=1).cpu().numpy()
    out = np.empty(len(legal_lists), dtype=np.int64)
    for i, legal in enumerate(legal_lists):
        if rng.random() < epsilon:
            out[i] = legal[int(rng.integers(len(legal)))]
        else:
            out[i] = int(greedy[i])
    return out


def _rollout(
    model: PolicyValueNet,
    compiled: CompiledRules,
    cfg: TrainingConfig,
    rng: np.random.Generator,
    epsilon: float,
    past_model: PolicyValueNet | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n_games = cfg.games_per_round
    modes = ["self", "random", "past"]
    weights = np.array(
        [cfg.self_play_frac, cfg.random_opponent_frac, cfg.past_opponent_frac], dtype=float
    )
    if past_model is None:
        weights[2] = 0.0
    if weights.sum() <= 0:
        weights[0] = 1.0
    weights = weights / weights.sum()

    games: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    for g in range(n_games):
        mode = str(rng.choice(modes, p=weights))
        seat_cur = g % 2
        rec: dict[str, Any] = {
            "state": initial_state(compiled),
            "mode": mode,
            "seat_cur": seat_cur,
            "decisions": [],
        }
        games.append(rec)
        if rec["state"].result == ONGOING:
            active.append(rec)

    model.eval()
    if past_model is not None:
        past_model.eval()

    while active:
        states = [g["state"] for g in active]
        x_all, s_all = batch_features(compiled, states)
        masks_np, legal_lists = _legal_masks(compiled, states)

        current_idx: list[int] = []
        past_idx: list[int] = []
        random_idx: list[int] = []
        for i, g in enumerate(active):
            st = g["state"]
            if g["mode"] == "self" or st.turn == g["seat_cur"]:
                current_idx.append(i)
            elif g["mode"] == "random":
                random_idx.append(i)
            else:
                past_idx.append(i)

        actions = np.zeros(len(active), dtype=np.int64)
        if current_idx:
            acts = _epsilon_greedy_actions(
                model,
                x_all[current_idx],
                s_all[current_idx],
                masks_np[current_idx],
                [legal_lists[i] for i in current_idx],
                rng,
                epsilon,
            )
            for k, i in enumerate(current_idx):
                actions[i] = acts[k]
        if past_idx and past_model is not None:
            acts = _epsilon_greedy_actions(
                past_model,
                x_all[past_idx],
                s_all[past_idx],
                masks_np[past_idx],
                [legal_lists[i] for i in past_idx],
                rng,
                max(epsilon, 0.1),
            )
            for k, i in enumerate(past_idx):
                actions[i] = acts[k]
        for i in random_idx:
            legal = legal_lists[i]
            actions[i] = legal[int(rng.integers(len(legal)))]

        current_set = set(current_idx)
        still_active: list[dict[str, Any]] = []
        for i, g in enumerate(active):
            st = states[i]
            a = int(actions[i])
            nxt = step(compiled, st, a)
            if i in current_set:
                g["decisions"].append(
                    {
                        "x": x_all[i],
                        "s": s_all[i],
                        "mask": masks_np[i],
                        "action": a,
                        "mover": st.turn,
                        "nxt": nxt if nxt.result == ONGOING else None,
                    }
                )
            g["state"] = nxt
            if nxt.result == ONGOING:
                still_active.append(g)
        active = still_active

    # build buffer entries; resolve terminal rewards and bootstrap targets
    entries: list[dict[str, Any]] = []
    p0_wins = p1_wins = draws = 0
    lengths: list[int] = []
    for g in games:
        res = g["state"].result
        lengths.append(g["state"].ply)
        if res == DRAW:
            draws += 1
        elif res == 0:
            p0_wins += 1
        elif res == 1:
            p1_wins += 1
        decisions = g["decisions"]
        if not decisions:
            continue
        # outcome value from each decision's mover perspective
        outcome_for_mover = []
        for d in decisions:
            if res == DRAW or res == ONGOING:
                outcome_for_mover.append(0.0)
            else:
                outcome_for_mover.append(1.0 if res == d["mover"] else -1.0)
        # next-state features for non-terminal decisions
        nonterm = [j for j, d in enumerate(decisions) if d["nxt"] is not None]
        nx_list = None
        ns_list = None
        nmask_list = None
        if nonterm:
            next_states = [decisions[j]["nxt"] for j in nonterm]
            nx_np, ns_np = batch_features(compiled, next_states)
            nm_np, _ = _legal_masks(compiled, next_states)
            nx_list, ns_list, nmask_list = nx_np, ns_np, nm_np
        nt_pos = {j: k for k, j in enumerate(nonterm)}
        n = len(decisions)
        for j, d in enumerate(decisions):
            is_last = j == n - 1
            if is_last and d["nxt"] is None:
                # this decision ended the game immediately
                if res == DRAW or res == ONGOING:
                    reward = 0.0
                else:
                    reward = 1.0 if res == d["mover"] else -1.0
                done = 1.0
                nx = np.zeros_like(d["x"])
                ns = np.zeros_like(d["s"])
                nmask = np.zeros_like(d["mask"])
            else:
                reward = 0.0
                done = 0.0
                k = nt_pos[j]
                nx = nx_list[k]
                ns = ns_list[k]
                nmask = nmask_list[k]
            entries.append(
                {
                    "x": d["x"],
                    "s": d["s"],
                    "mask": d["mask"],
                    "action": d["action"],
                    "reward": reward,
                    "done": done,
                    "nx": nx,
                    "ns": ns,
                    "nmask": nmask,
                    "ret": outcome_for_mover[j],
                }
            )
    stats = {
        "games": n_games,
        "p0_win_rate": p0_wins / n_games,
        "p1_win_rate": p1_wins / n_games,
        "draw_rate": draws / n_games,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "epsilon": epsilon,
        "transitions": len(entries),
    }
    return entries, stats


def _rollout_alphazero(
    model: PolicyValueNet,
    compiled: CompiledRules,
    cfg: TrainingConfig,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pure self-play with PUCT MCTS and visit-count policy targets."""
    n_games = int(cfg.games_per_round)
    games: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    for _ in range(n_games):
        st = initial_state(compiled)
        rec: dict[str, Any] = {"state": st, "decisions": []}
        games.append(rec)
        if st.result == ONGOING:
            active.append(rec)
    model.eval()

    while active:
        states = [g["state"] for g in active]
        roots = run_mcts(
            compiled,
            model,
            states,
            sims=int(cfg.search_sims),
            rng=rng,
            c_puct=float(cfg.c_puct),
            dirichlet_alpha=float(cfg.dirichlet_alpha),
            dirichlet_eps=float(cfg.dirichlet_eps),
        )
        x_all, s_all = batch_features(compiled, states)
        still_active: list[dict[str, Any]] = []
        for i, g in enumerate(active):
            st = states[i]
            root = roots[i]
            if not root.legal:
                raise RuntimeError("ongoing state has no legal actions in MCTS rollout")
            legal, pi = root_policy(root)
            temp = (
                float(cfg.temperature)
                if st.ply < int(cfg.temperature_moves)
                else float(cfg.temperature_final)
            )
            action = select_root_action(root, temp, rng)
            g["decisions"].append(
                {
                    "x": x_all[i].copy(),
                    "s": s_all[i].copy(),
                    "legal": legal,
                    "pi": pi,
                    "mover": int(st.turn),
                }
            )
            nxt = step(compiled, st, action)
            g["state"] = nxt
            if nxt.result == ONGOING:
                still_active.append(g)
        active = still_active

    entries: list[dict[str, Any]] = []
    p0_wins = p1_wins = draws = 0
    lengths: list[int] = []
    for g in games:
        res = g["state"].result
        lengths.append(g["state"].ply)
        if res == DRAW:
            draws += 1
        elif res == 0:
            p0_wins += 1
        elif res == 1:
            p1_wins += 1
        if not g["decisions"]:
            continue
        for d in g["decisions"]:
            if res == DRAW or res == ONGOING:
                z = 0.0
            else:
                z = 1.0 if res == d["mover"] else -1.0
            entries.append(
                {
                    "x": d["x"],
                    "s": d["s"],
                    "legal": d["legal"],
                    "pi": d["pi"],
                    "z": z,
                }
            )
    stats = {
        "games": n_games,
        "p0_win_rate": p0_wins / max(1, n_games),
        "p1_win_rate": p1_wins / max(1, n_games),
        "draw_rate": draws / max(1, n_games),
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "search_sims": int(cfg.search_sims),
        "transitions": len(entries),
    }
    return entries, stats


def _update_alphazero(
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    cfg: TrainingConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(buffer)
    if n == 0:
        return {"policy_loss": 0.0, "value_loss": 0.0}
    b = min(int(cfg.batch_size), n)
    action_space = model.action_space
    model.train()
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    for _ in range(int(cfg.updates_per_round)):
        idx = rng.integers(0, n, size=b)
        batch = [buffer[i] for i in idx]
        xs = torch.from_numpy(
            np.stack([e["x"] for e in batch]).astype(np.float32)
        )
        ss = torch.from_numpy(
            np.stack([e["s"] for e in batch]).astype(np.float32)
        )
        zs = torch.tensor([e["z"] for e in batch], dtype=torch.float32)
        legal_mask = torch.zeros((b, action_space), dtype=torch.bool)
        target = torch.zeros((b, action_space), dtype=torch.float32)
        for row, entry in enumerate(batch):
            acts = torch.as_tensor(
                np.asarray(entry["legal"], dtype=np.int64), dtype=torch.long
            )
            legal_mask[row, acts] = True
            target[row, acts] = torch.as_tensor(
                np.asarray(entry["pi"], dtype=np.float32), dtype=torch.float32
            )
        dev = model_device(model)
        xs = xs.to(dev)
        ss = ss.to(dev)
        zs = zs.to(dev)
        legal_mask = legal_mask.to(dev)
        target = target.to(dev)
        logits, values = model(xs, ss)
        masked = logits.masked_fill(~legal_mask, -1e9)
        log_probs = F.log_softmax(masked, dim=1)
        policy_loss = -(target * log_probs).sum(dim=1).mean()
        value_loss = F.mse_loss(values, zs)
        loss = cfg.policy_coef * policy_loss + cfg.az_value_coef * value_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        policy_loss_sum += float(policy_loss.item())
        value_loss_sum += float(value_loss.item())
    return {
        "policy_loss": policy_loss_sum / max(1, int(cfg.updates_per_round)),
        "value_loss": value_loss_sum / max(1, int(cfg.updates_per_round)),
    }


def _sync(target: PolicyValueNet, model: PolicyValueNet) -> None:
    target.load_state_dict(model.state_dict())


def _update(
    model: PolicyValueNet,
    target: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    buffer: deque,
    cfg: TrainingConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    n = len(buffer)
    if n == 0:
        return {"q_loss": 0.0, "value_loss": 0.0}
    b = min(cfg.batch_size, n)
    model.train()
    q_loss_sum = 0.0
    v_loss_sum = 0.0
    for _ in range(cfg.updates_per_round):
        idx = rng.integers(0, n, size=b)
        batch = [buffer[i] for i in idx]
        xs = torch.from_numpy(np.stack([e["x"] for e in batch]))
        ss = torch.from_numpy(np.stack([e["s"] for e in batch]))
        masks = torch.from_numpy(np.stack([e["mask"] for e in batch]))
        actions = torch.tensor([e["action"] for e in batch], dtype=torch.long)
        rewards = torch.tensor([e["reward"] for e in batch], dtype=torch.float32)
        done = torch.tensor([e["done"] for e in batch], dtype=torch.float32)
        nxs = torch.from_numpy(np.stack([e["nx"] for e in batch]))
        nss = torch.from_numpy(np.stack([e["ns"] for e in batch]))
        nmasks = torch.from_numpy(np.stack([e["nmask"] for e in batch]))
        rets = torch.tensor([e["ret"] for e in batch], dtype=torch.float32)
        dev = model_device(model)
        if dev.type != "cpu":
            xs = xs.to(dev)
            ss = ss.to(dev)
            masks = masks.to(dev)
            actions = actions.to(dev)
            rewards = rewards.to(dev)
            done = done.to(dev)
            nxs = nxs.to(dev)
            nss = nss.to(dev)
            nmasks = nmasks.to(dev)
            rets = rets.to(dev)
        if cfg.bootstrap:
            with torch.no_grad():
                nq, _ = target(nxs, nss)
                nq = nq.masked_fill(~nmasks, -1e9).max(dim=1).values
                target_vals = torch.where(done > 0.5, rewards, rewards - cfg.gamma * nq)
        else:
            # Monte Carlo targets: regress Q(s, a) on the eventual game outcome
            target_vals = rets
        q, v = model(xs, ss)
        qa = q.gather(1, actions[:, None]).squeeze(1)
        q_loss = F.smooth_l1_loss(qa, target_vals)
        v_loss = F.mse_loss(v, rets)
        loss = q_loss + cfg.value_coef * v_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if cfg.target_tau > 0:
            with torch.no_grad():
                for tp, mp in zip(target.parameters(), model.parameters()):
                    tp.mul_(1.0 - cfg.target_tau).add_(mp, alpha=cfg.target_tau)
        q_loss_sum += float(q_loss.item())
        v_loss_sum += float(v_loss.item())
    return {
        "q_loss": q_loss_sum / max(1, cfg.updates_per_round),
        "value_loss": v_loss_sum / max(1, cfg.updates_per_round),
    }


def train(
    compiled: CompiledRules,
    cfg: TrainingConfig | None = None,
    on_round: Callable[[int, dict[str, Any]], None] | None = None,
) -> TrainingResult:
    cfg = cfg or TrainingConfig()
    algorithm = str(cfg.algorithm).lower()
    if algorithm == "az":
        algorithm = "alphazero"
    if algorithm not in ("q", "alphazero"):
        raise ValueError(f"unknown training algorithm {cfg.algorithm!r}")
    if algorithm == "alphazero" and int(cfg.search_sims) < 1:
        raise ValueError("alphazero training requires search_sims >= 1")
    device = resolve_device(cfg.device)
    resolved_device = describe_device(device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model_cfg = default_model_config(
        compiled.w,
        compiled.h,
        in_channels=getattr(compiled, "feature_channels", 5),
        scalar_dim=feature_shapes(compiled)[1],
    )
    for key in ("channels", "emb", "hidden", "qk_dim"):
        override = getattr(cfg, key)
        if override is not None:
            model_cfg[key] = int(override)
    model = PolicyValueNet.from_config(model_cfg).to(device)
    if device.type == "privateuseone":
        # torch.optim.Adam's lerp_/foreach ops fall back to CPU on DirectML.
        optimizer: torch.optim.Optimizer = _DirectMLAdam(model.parameters(), lr=cfg.lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    buffer: deque = deque(maxlen=cfg.buffer_size)

    def clone_state() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    checkpoints: list[dict[str, torch.Tensor]] = [clone_state()]
    stats_list: list[dict[str, Any]] = []
    if algorithm == "alphazero":
        for r in range(1, cfg.rounds):
            entries, stats = _rollout_alphazero(model, compiled, cfg, rng)
            buffer.extend(entries)
            losses = _update_alphazero(model, optimizer, buffer, cfg, rng)
            stats.update(losses)
            stats["round"] = r
            stats["buffer_size"] = len(buffer)
            stats["algorithm"] = "alphazero"
            stats_list.append(stats)
            checkpoints.append(clone_state())
            if on_round is not None:
                on_round(r, stats)
        return TrainingResult(
            model_config=dict(model.config),
            config=asdict(cfg),
            checkpoints=checkpoints,
            stats=stats_list,
            device=resolved_device,
        )

    target = PolicyValueNet.from_config(model.config).to(device)
    _sync(target, model)
    span = max(1, cfg.rounds - 1)
    for r in range(1, cfg.rounds):
        frac = (r - 1) / span
        epsilon = cfg.epsilon_start + (cfg.epsilon_end - cfg.epsilon_start) * frac
        past_model: PolicyValueNet | None = None
        if cfg.past_opponent_frac > 0 and len(checkpoints) > 0:
            idx = int(rng.integers(0, len(checkpoints)))
            past_model = PolicyValueNet.from_config(model.config).to(device)
            past_model.load_state_dict(checkpoints[idx])
            past_model.eval()
        entries, stats = _rollout(model, compiled, cfg, rng, epsilon, past_model)
        buffer.extend(entries)
        losses = _update(model, target, optimizer, buffer, cfg, rng)
        if cfg.target_tau <= 0 and r % max(1, cfg.target_sync_every) == 0:
            _sync(target, model)
        stats.update(losses)
        stats["round"] = r
        stats["buffer_size"] = len(buffer)
        stats_list.append(stats)
        checkpoints.append(clone_state())
        if on_round is not None:
            on_round(r, stats)
    return TrainingResult(
        model_config=dict(model.config),
        config=asdict(cfg),
        checkpoints=checkpoints,
        stats=stats_list,
        device=resolved_device,
    )
