"""Full ruleset evaluation: train several seeds, play arenas, score criteria."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from autogamer.engine.game import (
    DRAW,
    ONGOING,
    CompiledRules,
    compile_rules,
    initial_state,
    legal_actions,
)
from autogamer.learn.device import describe_device, device_key, model_device, resolve_device
from autogamer.learn.features import batch_features
from autogamer.learn.mcts import root_policy, run_mcts
from autogamer.learn.model import PolicyValueNet
from autogamer.learn.train import TrainingConfig, TrainingResult, train
from autogamer.rules.complexity import program_complexity
from autogamer.rules.program import (
    IR_SCHEMA,
    IR_SCHEMA_VERSION,
    canonical_program,
    program_hash,
)
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import validate_program_playable
from .arena import GreedyAgent, MCTSAgent, NeuralAgent, RandomAgent, play_games
from .diagnostics import (
    analyze_utilization,
    behavior_profile,
    tension_details,
    trajectory_metrics,
)
from .ratings import fit_elo, match_record
from .solver import SolveResult, solve

from .calibration import (
    CALIBRATION_VERSION,
    DEFAULT_CONFIDENCE_Z,
    DEFAULT_CRITERIA_WEIGHTS,
    DEFAULT_FAMILY_RELIABILITY,
    DEFAULT_INTERESTING_THRESHOLD,
    DEFAULT_PLANNING_WEIGHT,
    apply_family_reliability,
    calibration_metadata,
    family_reliability_factor,
)

DEFAULT_WEIGHTS = dict(DEFAULT_CRITERIA_WEIGHTS)


@dataclass
class EvalConfig:
    fidelity: str = "full"
    rounds: int = 16
    seeds: int = 2
    games_anchor: int = 28
    games_ladder: int = 36
    games_gap: int = 32
    games_strong: int = 40
    opening_plies_max: int = 2
    solver_max_states: int = 20000
    use_solver: bool = True
    playouts: int = 16
    depth_min_gain: float = 35.0
    diversity_q_margin: float = 0.1
    search_eval_sims: int = 0
    search_eval_games: int = 8
    search_eval_c_puct: float = 1.5
    search_eval_weight: float = DEFAULT_PLANNING_WEIGHT
    # score reliability: overall score uses a confidence-adjusted lower bound
    # (LCB) across seeds/arena samples when score_lcb is enabled
    confidence_z: float = DEFAULT_CONFIDENCE_Z
    score_lcb: bool = True
    interesting_threshold: float = DEFAULT_INTERESTING_THRESHOLD
    # reduced-profile families (piece/Go) are reliability-shrunk toward 0.5 so
    # full scores are comparable with classic games and held-out verification
    family_reliability: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_FAMILY_RELIABILITY)
    )
    seed_base: int = 0
    device: str = "auto"  # auto, cpu, cuda[:N], mps, xpu, dml[:N] (or $AUTOGAMER_DEVICE)
    save_games_max: int = 4
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    train_overrides: dict[str, Any] = field(
        default_factory=lambda: {"games_per_round": 128, "updates_per_round": 24, "lr": 1e-3}
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def proxy_config(**overrides: Any) -> EvalConfig:
    base = dict(
        fidelity="proxy",
        rounds=8,
        seeds=1,
        games_anchor=14,
        games_ladder=18,
        games_gap=18,
        games_strong=20,
        solver_max_states=5000,
        playouts=8,
        train_overrides={"games_per_round": 64, "updates_per_round": 12, "lr": 1e-3},
    )
    base.update(overrides)
    return EvalConfig(**base)


def full_config(**overrides: Any) -> EvalConfig:
    base = dict(
        fidelity="full",
        rounds=16,
        seeds=2,
        games_anchor=28,
        games_ladder=36,
        games_gap=32,
        games_strong=40,
        solver_max_states=20000,
        playouts=16,
        search_eval_sims=2,
        search_eval_games=2,
        search_eval_weight=DEFAULT_PLANNING_WEIGHT,
        train_overrides={"games_per_round": 128, "updates_per_round": 24, "lr": 1e-3},
    )
    base.update(overrides)
    return EvalConfig(**base)


def verify_config(**overrides: Any) -> EvalConfig:
    """Deeper finalist check: more seeds/rounds/games and a larger network."""
    base = dict(
        fidelity="verified",
        rounds=24,
        seeds=3,
        games_anchor=32,
        games_ladder=44,
        games_gap=40,
        games_strong=56,
        solver_max_states=50000,
        playouts=16,
        search_eval_sims=4,
        search_eval_games=4,
        search_eval_weight=DEFAULT_PLANNING_WEIGHT,
        train_overrides={
            "games_per_round": 128,
            "updates_per_round": 24,
            "lr": 1e-3,
            "channels": 48,
            "emb": 48,
            "hidden": 96,
            "qk_dim": 24,
        },
    )
    base.update(overrides)
    return EvalConfig(**base)


def piece_config(fidelity: str = "full", **overrides: Any) -> EvalConfig:
    """Reduced evaluation profile for piece/royal rulesets (longer games, more branching)."""
    if fidelity == "proxy":
        base = dict(
            fidelity="proxy",
            rounds=3,
            seeds=1,
            games_anchor=4,
            games_ladder=6,
            games_gap=6,
            games_strong=6,
            use_solver=True,
            solver_max_states=0,
            playouts=4,
            train_overrides={"games_per_round": 16, "updates_per_round": 6, "lr": 1e-3},
        )
    else:
        base = dict(
            fidelity="full",
            rounds=12,
            seeds=2,
            games_anchor=12,
            games_ladder=14,
            games_gap=14,
            games_strong=16,
            use_solver=True,
            solver_max_states=0,
            playouts=8,
            search_eval_sims=2,
            search_eval_games=2,
            search_eval_weight=DEFAULT_PLANNING_WEIGHT,
            train_overrides={"games_per_round": 32, "updates_per_round": 12, "lr": 1e-3},
        )
    base.update(overrides)
    return EvalConfig(**base)


def go_config(fidelity: str = "full", **overrides: Any) -> EvalConfig:
    """Reduced evaluation profile for Go-mode rulesets (long scoring games)."""
    if fidelity == "proxy":
        base = dict(
            fidelity="proxy",
            rounds=3,
            seeds=1,
            games_anchor=4,
            games_ladder=6,
            games_gap=6,
            games_strong=6,
            use_solver=True,
            solver_max_states=0,
            playouts=4,
            train_overrides={"games_per_round": 16, "updates_per_round": 6, "lr": 1e-3},
        )
    else:
        base = dict(
            fidelity="full",
            rounds=12,
            seeds=2,
            games_anchor=12,
            games_ladder=14,
            games_gap=14,
            games_strong=16,
            use_solver=True,
            solver_max_states=0,
            playouts=6,
            search_eval_sims=2,
            search_eval_games=2,
            search_eval_weight=DEFAULT_PLANNING_WEIGHT,
            train_overrides={"games_per_round": 32, "updates_per_round": 12, "lr": 1e-3},
        )
    base.update(overrides)
    return EvalConfig(**base)


def _mix(seed: int, *parts: int) -> int:
    x = int(seed) & 0x7FFFFFFF
    for p in parts:
        x = (x * 1000003 + int(p) + 0x9E3779B1) & 0x7FFFFFFF
    return x


def band_score(win_rate: float) -> float:
    """Score closeness to the 70-90% target band, linear decay outside."""
    if 0.7 <= win_rate <= 0.9:
        return 1.0
    if win_rate < 0.7:
        return max(0.0, 1.0 - (0.7 - win_rate) / 0.3)
    return max(0.0, 1.0 - (win_rate - 0.9) / 0.3)


def _gap_pairs(rounds: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    seen = set()
    for hi in (max(2, rounds // 2), max(2, (3 * rounds) // 4), rounds - 1):
        hi = min(hi, rounds - 1)
        lo = hi // 2
        if lo >= 1 and hi > lo and (hi, lo) not in seen:
            seen.add((hi, lo))
            pairs.append((hi, lo))
    return pairs


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _binom_lower(wins: float, n: float, z: float) -> float:
    """Lower confidence bound for a binomial proportion (z<=0 gives point rate)."""
    if n <= 0:
        return 0.0
    p = float(wins) / float(n)
    if z <= 0.0:
        return max(0.0, min(1.0, p))
    return wilson_interval(float(wins), int(n), z=z)[0]


def _tension_from_traces(traces: list[list[float]]) -> tuple[float, int]:
    per_game: list[float] = []
    for tr in traces:
        if len(tr) < 3:
            continue
        mid = tr[len(tr) // 2]
        early_decided = abs(mid) > 0.7
        signs = [1 if v > 0.1 else (-1 if v < -0.1 else 0) for v in tr]
        nonzero = [s for s in signs if s != 0]
        flips = sum(1 for a, b in zip(nonzero, nonzero[1:]) if a != b)
        per_game.append(0.5 * (0.0 if early_decided else 1.0) + 0.5 * min(1.0, flips / 2.0))
    if not per_game:
        return 0.5, 0
    return float(np.mean(per_game)), len(per_game)


def _initial_q_viability(
    model: PolicyValueNet, compiled: CompiledRules, margin: float
) -> tuple[float, int, int, float]:
    st0 = initial_state(compiled)
    legal = legal_actions(compiled, st0)
    if not legal:
        return 0.0, 0, 0, 0.0
    x, s = batch_features(compiled, [st0])
    dev = model_device(model)
    with torch.no_grad():
        q, _ = model(torch.from_numpy(x).to(dev), torch.from_numpy(s).to(dev))
    q_np = q[0].cpu().numpy()
    q_legal = np.round(np.array([q_np[a] for a in legal], dtype=float), 6)
    best = float(q_legal.max())
    viable = int((q_legal >= best - margin).sum())
    if len(q_legal) > 1:
        ordered = np.sort(q_legal)[::-1]
        spread = float(ordered[0] - ordered[-1])
        gap_norm = float(ordered[0] - ordered[1]) / spread if spread > 1e-6 else 0.0
    else:
        gap_norm = 0.0
    return viable / len(legal), viable, len(legal), max(0.0, min(1.0, gap_norm))


def _normalized_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    if p.size <= 1:
        return 0.0
    p = p[p > 1e-12]
    if p.size <= 1:
        return 0.0
    p = p / p.sum()
    ent = -float((p * np.log(p)).sum())
    return max(0.0, min(1.0, ent / math.log(p.size)))


def _raw_opening_stats(
    model: PolicyValueNet, compiled: CompiledRules, state
) -> tuple[float, int]:
    legal = legal_actions(compiled, state)
    if not legal:
        return 0.0, 0
    x, s = batch_features(compiled, [state])
    dev = model_device(model)
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(x).to(dev), torch.from_numpy(s).to(dev))
    vals = logits[0].cpu().numpy()[legal].astype(np.float64)
    vals = vals - vals.max()
    probs = np.exp(vals)
    probs /= max(1e-12, float(probs.sum()))
    return _normalized_entropy(probs), len(legal)


def _mcts_opening_stats(
    model: PolicyValueNet,
    compiled: CompiledRules,
    state,
    sims: int,
    rng: np.random.Generator,
    c_puct: float,
) -> tuple[float, int, int]:
    root = run_mcts(
        compiled,
        model,
        [state],
        sims=sims,
        rng=rng,
        c_puct=c_puct,
    )[0]
    legal, probs = root_policy(root)
    if legal.size == 0:
        return 0.0, 0, 0
    return (
        _normalized_entropy(probs),
        int(np.count_nonzero(probs > 0.0)),
        int(legal.size),
    )


def _search_verification(
    compiled: CompiledRules,
    cfg: EvalConfig,
    models_by_seed: list[list[PolicyValueNet]],
) -> dict[str, Any] | None:
    """Optional MCTS-based lookahead check of finalist checkpoints."""
    if int(cfg.search_eval_sims) <= 0 or not models_by_seed:
        return None
    games = max(1, int(cfg.search_eval_games))
    sims = int(cfg.search_eval_sims)
    c_puct = float(cfg.search_eval_c_puct)
    skill_wins = skill_losses = skill_draws = 0
    skill_traces: list[list[float]] = []
    skill_results: list[int] = []
    lift_search_wins = lift_raw_wins = lift_draws = 0
    decisions = decision_changes = 0
    raw_entropies: list[float] = []
    mcts_entropies: list[float] = []
    mcts_visited: list[int] = []
    legal_counts: list[int] = []
    st0 = initial_state(compiled)

    for si, models in enumerate(models_by_seed):
        if not models:
            continue
        final_model = models[-1]
        raw_ent, n_legal = _raw_opening_stats(final_model, compiled, st0)
        raw_entropies.append(raw_ent)
        legal_counts.append(n_legal)
        mcts_ent, n_visited, _ = _mcts_opening_stats(
            final_model,
            compiled,
            st0,
            sims=sims,
            rng=np.random.default_rng(_mix(cfg.seed_base, si, 103, sims)),
            c_puct=c_puct,
        )
        mcts_entropies.append(mcts_ent)
        mcts_visited.append(n_visited)

        if len(models) >= 2:
            earlier_idx = max(0, (len(models) - 1) // 2)
            earlier_model = models[earlier_idx]
            skill_agent = MCTSAgent(
                final_model,
                sims=sims,
                c_puct=c_puct,
                name=f"mcts_final_s{si}",
            )
            early_agent = MCTSAgent(
                earlier_model,
                sims=sims,
                c_puct=c_puct,
                name=f"mcts_early_s{si}",
            )
            rg = play_games(
                compiled,
                skill_agent,
                early_agent,
                games,
                seed=_mix(cfg.seed_base, si, 101, sims),
                opening_plies_max=cfg.opening_plies_max,
                greedy=True,
                collect_values=True,
                collect_games=True,
            )
            skill_wins += int(rg["a_wins"])
            skill_losses += int(rg["b_wins"])
            skill_draws += int(rg["draws"])
            skill_traces.extend(rg.get("values", []))
            skill_results.extend(
                int(r["result"]) for r in rg.get("records", [])
            )

        lift_agent = MCTSAgent(
            final_model,
            sims=sims,
            c_puct=c_puct,
            name=f"mcts_lift_s{si}",
            track_policy_diff=True,
        )
        raw_agent = NeuralAgent(final_model, name=f"raw_final_s{si}")
        lr = play_games(
            compiled,
            lift_agent,
            raw_agent,
            games,
            seed=_mix(cfg.seed_base, si, 102, sims),
            opening_plies_max=cfg.opening_plies_max,
            greedy=True,
        )
        lift_search_wins += int(lr["a_wins"])
        lift_raw_wins += int(lr["b_wins"])
        lift_draws += int(lr["draws"])
        decisions += lift_agent.decisions
        decision_changes += lift_agent.decision_changes

    skill_games = skill_wins + skill_losses + skill_draws
    skill_rate = skill_wins / max(1, skill_games) if skill_games else 0.0
    lift_games = lift_search_wins + lift_raw_wins + lift_draws
    lift_search_rate = lift_search_wins / max(1, lift_games) if lift_games else 0.0
    lift_raw_rate = lift_raw_wins / max(1, lift_games) if lift_games else 0.0
    tdetails = tension_details(skill_traces, skill_results)
    return {
        "sims": sims,
        "games_per_match": games,
        "c_puct": c_puct,
        "skill": {
            "games": skill_games,
            "wins": skill_wins,
            "losses": skill_losses,
            "draws": skill_draws,
            "win_rate": skill_rate,
            "draw_rate": skill_draws / max(1, skill_games) if skill_games else 0.0,
            "loss_rate": skill_losses / max(1, skill_games) if skill_games else 0.0,
            "band_score": band_score(skill_rate),
            "ci95": list(wilson_interval(skill_wins, skill_games)),
        },
        "lift": {
            "games": lift_games,
            "search_wins": lift_search_wins,
            "raw_wins": lift_raw_wins,
            "draws": lift_draws,
            "search_win_rate": lift_search_rate,
            "raw_win_rate": lift_raw_rate,
        },
        "decisions": decisions,
        "decision_changes": decision_changes,
        "decision_change_rate": decision_changes / max(1, decisions) if decisions else 0.0,
        "opening": {
            "legal_actions": float(np.mean(legal_counts)) if legal_counts else 0.0,
            "raw_entropy": float(np.mean(raw_entropies)) if raw_entropies else 0.0,
            "mcts_entropy": float(np.mean(mcts_entropies)) if mcts_entropies else 0.0,
            "mcts_visited_actions": float(np.mean(mcts_visited)) if mcts_visited else 0.0,
        },
        "tension": tdetails,
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def _invalid_record(
    program: dict[str, Any],
    cfg: EvalConfig,
    errors: list[str],
    stats: dict,
) -> dict[str, Any]:
    prog = canonical_program(program)
    p_hash = program_hash(prog)
    return _jsonable(
        {
            "program_hash": p_hash,
            "program": prog,
            "summary": program_summary(prog),
            "valid": False,
            "errors": errors,
            "fidelity": cfg.fidelity,
            "score": 0.0,
            "calibration_version": CALIBRATION_VERSION,
            "interesting": False,
            "criteria": {},
            "descriptors": {"random": stats},
            "training": {},
            "sample_games": [],
            "config": cfg.to_dict(),
        }
    )


def evaluate_program(
    program: dict[str, Any],
    cfg: EvalConfig | None = None,
    save_games: bool = False,
    model_dir: str | None = None,
    progress: Callable[[str], None] | None = None,
    model_config_override: dict | None = None,
) -> dict[str, Any]:
    """Validate, train and score one canonical rule program."""
    cfg = cfg or full_config()
    prog = canonical_program(program)
    p_hash = program_hash(prog)
    ok, errors, stats = validate_program_playable(
        prog, playouts=cfg.playouts, seed=cfg.seed_base
    )
    if not ok:
        return _invalid_record(prog, cfg, errors, stats)
    compiled = compile_rules(prog)
    r_hash = p_hash
    device = resolve_device(cfg.device)
    device_label = describe_device(device)
    if progress:
        progress(f"[{r_hash}] {program_summary(prog)}")

    piece_mode = bool(getattr(compiled, "piece_mode", False))
    go_mode = bool(getattr(compiled, "go_mode", False))
    solver = SolveResult(False, None, 0, None, "disabled")
    if cfg.use_solver and piece_mode:
        solver = SolveResult(False, None, 0, None, "exact solver not supported for piece rulesets")
    elif cfg.use_solver and go_mode:
        solver = SolveResult(False, None, 0, None, "exact solver not supported for Go rulesets")
    elif cfg.use_solver:
        solver = solve(compiled, max_states=cfg.solver_max_states)

    # ---- training phase -------------------------------------------------
    trained: list[TrainingResult] = []
    models_by_seed: list[list[PolicyValueNet]] = []
    for si in range(cfg.seeds):
        overrides = dict(cfg.train_overrides)
        overrides.pop("device", None)
        tc = TrainingConfig(
            rounds=cfg.rounds,
            seed=cfg.seed_base + si,
            device=device_key(device),
            **overrides,
        )
        res = train(compiled, tc)
        trained.append(res)
        models = [res.load_checkpoint(r, device=device) for r in range(cfg.rounds)]
        models_by_seed.append(models)
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)
            payload = {
                "model_config": res.model_config,
                "state_dict": res.checkpoints[-1],
                "program": prog,
                "seed": si,
            }
            torch.save(payload, os.path.join(model_dir, f"{r_hash}_s{si}.pt"))
        if progress:
            last = res.stats[-1] if res.stats else {}
            if "policy_loss" in last:
                progress(
                    f"[{r_hash}] seed {si}: p0win={last.get('p0_win_rate', 0):.2f} "
                    f"draw={last.get('draw_rate', 0):.2f} "
                    f"policy_loss={last.get('policy_loss', 0):.3f} "
                    f"value_loss={last.get('value_loss', 0):.3f}"
                )
            else:
                progress(
                    f"[{r_hash}] seed {si}: p0win={last.get('p0_win_rate', 0):.2f} "
                    f"draw={last.get('draw_rate', 0):.2f} qloss={last.get('q_loss', 0):.3f}"
                )

    # ---- arena phase ----------------------------------------------------
    matches: list[dict] = []
    gap_wins = gap_losses = gap_draws = 0
    seed_curves_raw: dict[int, list[str]] = {}
    final_agents: list[NeuralAgent] = []
    viable_fracs: list[float] = []
    nearest_open: list[int] = []
    decision_margins: list[float] = []
    gap_pair_stats: dict[str, dict[str, int]] = {}

    for si in range(cfg.seeds):
        models = models_by_seed[si]
        agents = [NeuralAgent(m, name=f"s{si}_r{r}") for r, m in enumerate(models)]
        final_agents.append(agents[-1])
        rand = RandomAgent()
        greedy = GreedyAgent()
        ids: list[str] = []
        for r in range(cfg.rounds):
            idr = f"s{si}_r{r}"
            ids.append(idr)
            rr = play_games(
                compiled,
                agents[r],
                rand,
                cfg.games_anchor,
                seed=_mix(cfg.seed_base, si, r, 1),
                opening_plies_max=cfg.opening_plies_max,
            )
            matches.append(match_record(idr, "random", rr))
            rg = play_games(
                compiled,
                agents[r],
                greedy,
                cfg.games_anchor,
                seed=_mix(cfg.seed_base, si, r, 2),
                opening_plies_max=cfg.opening_plies_max,
            )
            matches.append(match_record(idr, "greedy", rg))
            if r >= 1:
                rl = play_games(
                    compiled,
                    agents[r],
                    agents[r - 1],
                    cfg.games_ladder,
                    seed=_mix(cfg.seed_base, si, r, 3),
                    opening_plies_max=cfg.opening_plies_max,
                )
                matches.append(match_record(idr, ids[r - 1], rl))
        seed_curves_raw[si] = ids
        for hi, lo in _gap_pairs(cfg.rounds):
            rgap = play_games(
                compiled,
                agents[hi],
                agents[lo],
                cfg.games_gap,
                seed=_mix(cfg.seed_base, si, hi, 4, lo),
                opening_plies_max=cfg.opening_plies_max,
            )
            gap_wins += rgap["a_wins"]
            gap_losses += rgap["b_wins"]
            gap_draws += rgap["draws"]
            pkey = f"{hi}-{lo}"
            pstat = gap_pair_stats.setdefault(pkey, {"wins": 0, "losses": 0, "draws": 0})
            pstat["wins"] += rgap["a_wins"]
            pstat["losses"] += rgap["b_wins"]
            pstat["draws"] += rgap["draws"]
            matches.append(match_record(ids[hi], ids[lo], rgap))
        frac, n_viable, n_legal, margin_norm = _initial_q_viability(
            models[-1], compiled, cfg.diversity_q_margin
        )
        viable_fracs.append(frac)
        nearest_open.append(n_viable)
        decision_margins.append(margin_norm)

    # strong-vs-strong matches
    p0_wins = p1_wins = strong_draws = 0
    strong_lengths: list[int] = []
    strong_traces: list[list[float]] = []
    strong_results: list[int] = []
    strong_records: list[dict[str, Any]] = []
    sample_games: list[dict[str, Any]] = []
    if cfg.seeds >= 2:
        strong_pairs = [
            (models_by_seed[i], models_by_seed[j])
            for i in range(cfg.seeds)
            for j in range(i + 1, cfg.seeds)
        ]
    else:
        strong_pairs = [(models_by_seed[0], models_by_seed[0])]
    for pi, (mi, mj) in enumerate(strong_pairs):
        ai = NeuralAgent(mi[-1], name=f"strong_{pi}_a")
        aj = NeuralAgent(mj[-1], name=f"strong_{pi}_b") if mi is not mj else ai
        rs_match = play_games(
            compiled,
            ai,
            aj,
            cfg.games_strong,
            seed=_mix(cfg.seed_base, pi, 5),
            opening_plies_max=cfg.opening_plies_max,
            greedy=True,
            collect_values=True,
            collect_games=True,
        )
        p0_wins += rs_match["p0_wins"]
        p1_wins += rs_match["p1_wins"]
        strong_draws += rs_match["draws"]
        records = rs_match.get("records", [])
        strong_records.extend(records)
        strong_lengths.extend(int(x["length"]) for x in records)
        strong_traces.extend(rs_match.get("values", []))
        strong_results.extend(int(x["result"]) for x in records)
        if save_games and len(sample_games) < cfg.save_games_max:
            for rec in records[: max(0, cfg.save_games_max - len(sample_games))]:
                sample_games.append(
                    {
                        "actions": rec["actions"],
                        "result": rec["result"],
                        "length": rec["length"],
                        "pair": pi,
                    }
                )
    n_strong = p0_wins + p1_wins + strong_draws
    strong_draw_rate = strong_draws / max(1, n_strong)
    strong_p0_rate = p0_wins / max(1, n_strong)
    strong_p1_rate = p1_wins / max(1, n_strong)
    strong_mean_length = float(np.mean(strong_lengths)) if strong_lengths else 0.0

    search_verification = _search_verification(compiled, cfg, models_by_seed)

    # ---- ratings & depth ------------------------------------------------
    ratings = fit_elo(matches, anchor_shift="random")
    seed_curves: list[list[float]] = []
    for si in range(cfg.seeds):
        ids = seed_curves_raw[si]
        seed_curves.append([ratings.get(idr, 0.0) for idr in ids])
    mean_curve = [float(np.mean([c[r] for c in seed_curves])) for r in range(cfg.rounds)]
    per_seed_counts: list[int] = []
    for curve in seed_curves:
        best = curve[0]
        cnt = 0
        for r in range(1, cfg.rounds):
            if curve[r] > best + cfg.depth_min_gain:
                cnt += 1
                best = curve[r]
        per_seed_counts.append(cnt)
    raw_depth_count = float(np.mean(per_seed_counts)) if per_seed_counts else 0.0
    mean_best = mean_curve[0]
    mean_curve_count = 0
    for r in range(1, cfg.rounds):
        if mean_curve[r] > mean_best + cfg.depth_min_gain:
            mean_curve_count += 1
            mean_best = mean_curve[r]
    # Robust depth: with multiple training seeds, an improving round only
    # counts if the average curve improves and at least half of the seeds show a
    # meaningful gain of their own.  This prevents one lucky seed from making a
    # noisy ruleset look deep.
    if cfg.seeds >= 2:
        best_by_seed = [curve[0] for curve in seed_curves]
        best_mean = mean_curve[0]
        robust_count = 0
        for r in range(1, cfg.rounds):
            seed_gains = [curve[r] - best for curve, best in zip(seed_curves, best_by_seed)]
            improved = sum(1 for g in seed_gains if g > 0.5 * cfg.depth_min_gain)
            mean_gain = mean_curve[r] - best_mean
            if (
                mean_gain > cfg.depth_min_gain
                and improved >= (cfg.seeds + 1) // 2
                and max(seed_gains) > cfg.depth_min_gain
            ):
                robust_count += 1
                best_mean = mean_curve[r]
            for i in range(cfg.seeds):
                if seed_curves[i][r] > best_by_seed[i]:
                    best_by_seed[i] = seed_curves[i][r]
        depth_count = float(robust_count)
    else:
        depth_count = float(mean_curve_count)
    depth_frac = depth_count / max(1, cfg.rounds - 1)
    # A game small enough for the exact solver gets little credit for "depth":
    # whatever learning curve it shows is within a solved, small state space.
    solved_factor = 0.25 if solver.solved else 1.0
    depth_score = max(0.0, min(1.0, depth_frac * solved_factor))

    # ---- criteria -------------------------------------------------------
    gap_games = gap_wins + gap_losses + gap_draws
    gap_win_rate = gap_wins / max(1, gap_games)
    gap_draw_rate = gap_draws / max(1, gap_games)
    gap_loss_rate = gap_losses / max(1, gap_games)
    skill_band_raw = band_score(gap_win_rate)
    skill_ci = wilson_interval(gap_wins, gap_games)
    # Fewer arena games make the skill estimate noisier; shrink toward zero
    # confidence when the sample is very small (matters for reduced profiles).
    skill_reliability = min(1.0, math.sqrt(gap_games / 40.0)) if gap_games > 0 else 0.0
    skill_band = skill_band_raw * skill_reliability

    decisive = p0_wins + p1_wins
    balance_raw = 1.0 - abs(p0_wins - p1_wins) / decisive if decisive > 0 else 1.0
    solver_forced = bool(solver.solved and solver.value not in (None, 0))
    balance = min(balance_raw, 0.25) if solver_forced else balance_raw
    balance_ci = wilson_interval(p0_wins, decisive) if decisive > 0 else (0.0, 1.0)
    decisiveness = 1.0 - strong_draw_rate
    # if exact play is a draw, top-level games are draw-dominated
    if solver.solved and solver.value == 0:
        decisiveness *= 0.5

    base_tension, tension_games = _tension_from_traces(strong_traces)
    tdetails = tension_details(strong_traces, strong_results)
    tension = max(
        0.0,
        min(
            1.0,
            0.55 * base_tension
            + 0.20 * min(1.0, tdetails["mean_lead_changes"] / 2.0)
            + 0.15 * tdetails["comeback_rate"]
            + 0.10 * (1.0 - tdetails["early_decided_rate"]),
        ),
    )

    strong_sequences = [rec.get("actions", []) for rec in strong_records]
    traj = trajectory_metrics(compiled, strong_sequences)
    viable_fraction = float(np.mean(viable_fracs)) if viable_fracs else 0.0
    solver_opt_fraction: float | None = None
    if solver.solved and solver.optimal_actions is not None:
        st0 = initial_state(compiled)
        n0 = len(legal_actions(compiled, st0))
        if n0 > 0:
            solver_opt_fraction = len(solver.optimal_actions) / n0
    decision_margin = float(np.mean(decision_margins)) if decision_margins else 0.0
    behavior_diversity = (
        0.50 * max(0.0, min(1.0, traj["unique_state_ratio"]))
        + 0.25 * max(0.0, min(1.0, traj["opening_diversity"]))
        + 0.25 * decision_margin
    )
    primary_diversity = solver_opt_fraction if solver_opt_fraction is not None else viable_fraction
    diversity = 0.65 * primary_diversity + 0.35 * behavior_diversity

    # Rule-utilization diagnostics: reward live rules and penalize modules that
    # are declared but can never fire in sampled play.
    utilization = analyze_utilization(
        compiled,
        strong_sequences,
        random_playouts=4 if (piece_mode or go_mode) else 8,
        seed=cfg.seed_base,
    )
    complexity_info = program_complexity(prog)
    behavior = behavior_profile(
        compiled,
        action_sequences=strong_sequences,
        game_results=[int(r.get("result", DRAW)) for r in strong_records],
        random_stats=stats,
        utilization=utilization,
        trajectory=traj,
        tension=tdetails,
        complexity=complexity_info,
        search_verification=search_verification,
    )

    criteria_vals = {
        "depth": depth_score,
        "skill": skill_band,
        "balance": max(0.0, min(1.0, balance)),
        "decisiveness": max(0.0, min(1.0, decisiveness)),
        "tension": max(0.0, min(1.0, tension)),
        "diversity": max(0.0, min(1.0, diversity)),
    }
    # Confidence-adjusted lower bounds for each criterion.  Ranking by these
    # prevents small-sample lucky spikes from dominating the archive/search.
    z = max(0.0, float(cfg.confidence_z))
    depth_lower = depth_score
    if cfg.seeds >= 2 and per_seed_counts:
        seed_counts = np.asarray(per_seed_counts, dtype=float)
        se_counts = (
            float(seed_counts.std(ddof=1)) / math.sqrt(len(seed_counts))
            if len(seed_counts) > 1
            else 0.0
        )
        lower_count = max(0.0, float(seed_counts.mean()) - z * se_counts)
        depth_lower = max(
            0.0,
            min(
                depth_score,
                lower_count / max(1, cfg.rounds - 1) * solved_factor,
            ),
        )
    skill_lower = max(0.0, min(skill_band, band_score(_binom_lower(gap_wins, gap_games, z)) * skill_reliability))
    if decisive > 0:
        p0_dec = p0_wins / decisive
        se_balance = 2.0 * math.sqrt(max(0.0, p0_dec * (1.0 - p0_dec) / decisive))
        balance_lower = max(0.0, min(balance, balance - z * se_balance))
    else:
        balance_lower = balance
    if solver_forced:
        balance_lower = min(balance_lower, 0.25)
    decisiveness_lower = (
        max(0.0, min(decisiveness, _binom_lower(decisive, n_strong, z)))
        if n_strong > 0
        else decisiveness
    )
    if solver.solved and solver.value == 0:
        decisiveness_lower *= 0.5
    if tension_games > 0 and z > 0.0:
        tension_se = math.sqrt(max(0.0, tension * (1.0 - tension) / tension_games))
        tension_lower = max(0.0, min(tension, tension - z * tension_se))
    else:
        tension_lower = tension
    diversity_n = max(1, len(strong_sequences) + len(viable_fracs))
    if z > 0.0:
        diversity_se = math.sqrt(max(0.0, diversity * (1.0 - diversity) / diversity_n))
        diversity_lower = max(0.0, min(diversity, diversity - z * diversity_se))
    else:
        diversity_lower = diversity
    criteria_lower = {
        "depth": max(0.0, min(1.0, depth_lower)),
        "skill": max(0.0, min(1.0, skill_lower)),
        "balance": max(0.0, min(1.0, balance_lower)),
        "decisiveness": max(0.0, min(1.0, decisiveness_lower)),
        "tension": max(0.0, min(1.0, tension_lower)),
        "diversity": max(0.0, min(1.0, diversity_lower)),
    }
    planning_info: dict[str, Any] | None = None
    planning_lower: float | None = None
    planning_weight = float(cfg.search_eval_weight)
    if search_verification is not None and planning_weight > 0.0:
        sv = search_verification
        sv_skill = sv["skill"]["band_score"]
        lift_rate = float(sv["lift"]["search_win_rate"])
        lift_score = max(0.0, min(1.0, (lift_rate - 0.5) / 0.3))
        planning_score = 0.5 * sv_skill + 0.5 * lift_score
        sv_skill_lower = min(
            sv_skill,
            band_score(_binom_lower(sv["skill"]["wins"], sv["skill"]["games"], z)),
        )
        lift_lower = max(
            0.0,
            min(
                1.0,
                (
                    _binom_lower(sv["lift"]["search_wins"], sv["lift"]["games"], z)
                    - 0.5
                )
                / 0.3,
            ),
        )
        planning_lower = 0.5 * sv_skill_lower + 0.5 * lift_lower
        planning_info = {
            "score": planning_score,
            "lower_score": planning_lower,
            "skill_band": sv_skill,
            "skill_band_lower": sv_skill_lower,
            "lift_score": lift_score,
            "lift_score_lower": lift_lower,
        }
        criteria_vals["planning"] = planning_score
        criteria_lower["planning"] = planning_lower

    def _blend(vals: dict[str, float]) -> float:
        raw = float(
            sum(
                cfg.weights.get(k, 0.0) * v
                for k, v in vals.items()
                if k != "planning"
            )
        )
        if planning_info is not None and "planning" in vals:
            w = max(0.0, min(1.0, planning_weight))
            raw = (1.0 - w) * raw + w * float(vals["planning"])
        return max(0.0, min(1.0, raw))

    raw_point = _blend(criteria_vals)
    raw_lower = _blend(criteria_lower)
    point_score = max(0.0, min(1.0, raw_point * utilization["multiplier"]))
    lower_score = max(0.0, min(1.0, raw_lower * utilization["multiplier"]))
    family = "go" if go_mode else ("pieces" if piece_mode else "classic")
    fam_factor = family_reliability_factor(
        family,
        cfg.fidelity,
        getattr(cfg, "family_reliability", None),
    )
    point_before_family = point_score
    lower_before_family = lower_score
    raw_point_before_family = raw_point
    raw_lower_before_family = raw_lower
    if fam_factor != 1.0:
        point_score = apply_family_reliability(point_score, fam_factor)
        lower_score = apply_family_reliability(lower_score, fam_factor)
        raw_point = apply_family_reliability(raw_point, fam_factor)
        raw_lower = apply_family_reliability(raw_lower, fam_factor)
    score = lower_score if cfg.score_lcb else point_score
    raw_score = raw_lower if cfg.score_lcb else raw_point
    calibration = calibration_metadata(
        weights=cfg.weights,
        planning_weight=planning_weight,
        confidence_z=z,
        interesting_threshold=cfg.interesting_threshold,
        score_lcb=bool(cfg.score_lcb),
        family=family,
        fidelity=cfg.fidelity,
        family_reliability=getattr(cfg, "family_reliability", None),
    )

    last_train_stats = trained[-1].stats[-1] if trained and trained[-1].stats else {}
    board = prog["board"]
    setup = prog["setup"]
    p0_spec = prog["players"][0]
    p1_spec = prog["players"][1]
    record = {
        "program_hash": r_hash,
        "program": prog,
        "summary": program_summary(prog),
        "valid": True,
        "errors": [],
        "fidelity": cfg.fidelity,
        "score": score,
        "score_point": point_score,
        "score_confidence": {
            "z": z,
            "lcb_enabled": bool(cfg.score_lcb),
            "point": point_score,
            "lower": lower_score,
            "family": family,
            "family_reliability": fam_factor,
            "calibration_version": CALIBRATION_VERSION,
        },
        "calibration_version": CALIBRATION_VERSION,
        "calibration": calibration,
        "score_before_family_calibration": {
            "point": point_before_family,
            "lower": lower_before_family,
            "raw_point": raw_point_before_family,
            "raw_lower": raw_lower_before_family,
        },
        "score_before_utilization": raw_score,
        "score_point_before_utilization": raw_point,
        "utilization_multiplier": utilization["multiplier"],
        "interesting": bool(score >= cfg.interesting_threshold),
        "criteria": {
            "depth": {
                "score": depth_score,
                "count": depth_count,
                "frac": depth_frac,
                "solved_factor": solved_factor,
                "per_seed_counts": per_seed_counts,
                "raw_depth_count": raw_depth_count,
                "robust": bool(cfg.seeds >= 2),
                "mean_curve_count": mean_curve_count,
                "mean_curve": mean_curve,
                "curves": seed_curves,
                "min_gain": cfg.depth_min_gain,
                "ratings": ratings,
            },
            "skill": {
                "score": skill_band,
                "win_rate": gap_win_rate,
                "draw_rate": gap_draw_rate,
                "loss_rate": gap_loss_rate,
                "decisive_rate": (gap_wins + gap_losses) / max(1, gap_games),
                "band_score": skill_band,
                "band_raw": skill_band_raw,
                "reliability": skill_reliability,
                "ci95": list(skill_ci),
                "per_pair": gap_pair_stats,
                "games": gap_games,
                "wins": gap_wins,
                "losses": gap_losses,
                "draws": gap_draws,
            },
            "balance": {
                "score": balance,
                "raw": balance_raw,
                "p0_win_rate": strong_p0_rate,
                "p1_win_rate": strong_p1_rate,
                "draw_rate": strong_draw_rate,
                "seat_ci95": list(balance_ci),
                "solver_forced_win": solver_forced,
            },
            "decisiveness": {"score": decisiveness, "draw_rate": strong_draw_rate},
            "tension": {
                "score": tension,
                "base_score": base_tension,
                "games_with_trace": tension_games,
                **tdetails,
            },
            "diversity": {
                "score": diversity,
                "viable_fraction": viable_fraction,
                "viable_openings": nearest_open,
                "solver_optimal_fraction": solver_opt_fraction,
                "decision_margin": decision_margin,
                "unique_state_ratio": traj["unique_state_ratio"],
                "opening_diversity": traj["opening_diversity"],
            },
            **({"planning": planning_info} if planning_info is not None else {}),
        },
        "descriptors": {
            "board": f"{board['width']}x{board['height']}",
            "topology": str(board.get("topology", "square") or "square"),
            "win_type": p0_spec.get("win_type", "line"),
            "k": p0_spec.get("k", 0),
            "mode": setup["mode"],
            "placement": p0_spec.get("placement"),
            "movement": p0_spec.get("movement"),
            "capture": p0_spec.get("capture"),
            "pie_rule": bool(setup.get("pie_rule", False)),
            "misere": bool(p0_spec.get("misere", False)),
            "asymmetric": bool(p0_spec != p1_spec),
            "piece_mode": piece_mode,
            "piece_types": [str(p.get("id", "")) for p in setup.get("pieces", [])] if piece_mode else [],
            "initial_piece_count": len(setup.get("initial_pieces", [])) if piece_mode else 0,
            "go_mode": go_mode,
            "komi": setup.get("komi", 0.0) if go_mode else None,
            "ko_rule": setup.get("ko_rule", "simple") if go_mode else None,
            "allow_suicide": bool(setup.get("allow_suicide", False)) if go_mode else None,
            "passes_to_end": setup.get("passes_to_end", 2) if go_mode else None,
            "repetition_limit": setup.get("repetition_limit"),
            "max_turns": setup.get("max_turns"),
            "live_modules": [m for m in utilization["declared"] if m not in utilization["dead"]],
            "rule_usage": utilization,
            "complexity": complexity_info,
            "behavior": behavior,
            "rule_program": {
                "schema": IR_SCHEMA,
                "version": IR_SCHEMA_VERSION,
                "hash": p_hash,
            },
            "trajectory": traj,
            "random": stats,
            "solver": {
                "solved": solver.solved,
                "value": solver.value,
                "states": solver.states,
                "reason": solver.reason,
                "optimal_actions": len(solver.optimal_actions) if solver.optimal_actions is not None else None,
            },
            "strong_games": n_strong,
            "strong_mean_length": strong_mean_length,
            **(
                {"search_verification": search_verification}
                if search_verification is not None
                else {}
            ),
        },
        "training": {
            "rounds": cfg.rounds,
            "seeds": cfg.seeds,
            "device": device_label,
            "train_overrides": cfg.train_overrides,
            "final_selfplay": last_train_stats,
        },
        "sample_games": sample_games,
        "config": cfg.to_dict(),
    }
    for name, lower_v in criteria_lower.items():
        entry = record.get("criteria", {}).get(name)
        if isinstance(entry, dict):
            entry["lower_score"] = lower_v
    record["criteria_lower"] = criteria_lower
    return _jsonable(record)
