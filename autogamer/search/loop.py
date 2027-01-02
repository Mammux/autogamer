"""Time-budgeted evolution loop with cheap proxy evaluation and full promotion.

Supports sequential execution (workers=1) or a process pool of workers, plus an
optional shared on-disk cache.  The main process owns the archive, run store and
shared cache; workers only run evaluations and return records.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from autogamer.eval.calibration import (
    DEFAULT_CONFIRM_THRESHOLD,
    DEFAULT_VERIFY_SPECIAL_THRESHOLD,
)
from autogamer.eval.evaluate import EvalConfig, go_config, piece_config, verify_config
from autogamer.eval.evaluate import full_config as make_full_config
from autogamer.eval.evaluate import proxy_config as make_proxy_config
from autogamer.rules import BUILTINS
from autogamer.rules.complexity import program_complexity
from autogamer.rules.program import canonical_program, program_hash
from autogamer.rules.program_canonical import symmetry_key
from autogamer.rules.program_ops import OPERATOR_NAMES, random_program
from autogamer.rules.search_mutate import (
    canonicalize_program_for_search,
    program_family,
    program_from_record,
    program_quick_viable,
    propose_program_module_recombination,
    propose_program_mutation,
    propose_program_recombination,
)
from .archive import Archive, archive_key
from .coverage import coverage_rarity, coverage_summary, feature_counts as compute_feature_counts, record_features
from .cache import EvalCache, config_fingerprint
from .store import RunStore
from .worker import error_record, evaluate_worker


class SyncExecutor:
    """Minimal ProcessPoolExecutor-compatible executor that runs jobs inline."""

    def submit(self, fn, *args, **kwargs) -> Future:
        fut: Future = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # mirror Future semantics
            fut.set_exception(exc)
        return fut

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:  # pragma: no cover - trivial
        pass


# Frontier mechanics whose mutation operators are boosted while the feature is
# under-represented in the evaluated rule-program space.
_FRONTIER_FEATURE_TARGETS: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("reserve", ("reserve",), 0.02),
    ("chain_capture", ("chain_capture",), 0.02),
    ("regions", ("regions",), 0.03),
    ("topology:graph", ("graph_edges", "graph_terminals"), 0.15),
    ("promotion", ("promotion",), 0.02),
    ("displacement:push", ("displacement",), 0.03),
    ("displacement:swap", ("displacement",), 0.03),
    ("cooldown", ("resources",), 0.02),
    ("limited_uses", ("resources",), 0.02),
)

_OP_STAT_INT_FIELDS = (
    "attempts", "valid", "full", "full_valid", "full_good",
    "confirmed", "confirmed_valid", "confirmed_good",
)
_OP_STAT_FLOAT_FIELDS = (
    "full_score_sum", "confirmed_score_sum", "successes", "failures",
)


def _new_operator_stat() -> dict[str, Any]:
    stat: dict[str, Any] = {k: 0 for k in _OP_STAT_INT_FIELDS}
    for k in _OP_STAT_FLOAT_FIELDS:
        stat[k] = 0.0
    return stat


def _normalize_operator_stat(raw: Any) -> dict[str, Any]:
    stat = _new_operator_stat()
    if isinstance(raw, dict):
        for k in _OP_STAT_INT_FIELDS:
            try:
                stat[k] = int(raw.get(k, 0) or 0)
            except (TypeError, ValueError):
                stat[k] = 0
        for k in _OP_STAT_FLOAT_FIELDS:
            try:
                stat[k] = float(raw.get(k, 0.0) or 0.0)
            except (TypeError, ValueError):
                stat[k] = 0.0
    return stat


def _merge_operator_stats(stats_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for stats in stats_list:
        for op, raw in (stats or {}).items():
            dst = merged.setdefault(str(op), _new_operator_stat())
            st = _normalize_operator_stat(raw)
            for k in _OP_STAT_INT_FIELDS:
                dst[k] += int(st[k])
            for k in _OP_STAT_FLOAT_FIELDS:
                dst[k] += float(st[k])
    return merged


def operator_posterior(stat: dict[str, Any], prior: float = 1.0) -> tuple[float, float]:
    """Beta posterior mean and standard deviation for one operator."""
    p = max(1e-6, float(prior))
    alpha = p + float(stat.get("successes", 0.0))
    beta = p + float(stat.get("failures", 0.0))
    total = max(1e-9, alpha + beta)
    mean = alpha / total
    variance = alpha * beta / (total * total * (total + 1.0))
    return mean, math.sqrt(max(0.0, variance))


@dataclass
class SearchConfig:
    budget_seconds: float = 300.0
    seed: int = 0
    proxy_config: EvalConfig = field(default_factory=make_proxy_config)
    full_config: EvalConfig = field(default_factory=make_full_config)
    promote_threshold: float = 0.5
    promote_batch: int = 4
    # successive-halving style promotion: wait for a cohort and only advance
    # its top-scoring candidate instead of promoting every proxy >= threshold
    cohort_promotion: bool = True
    seed_full_top: int = 3
    restart_prob: float = 0.12
    builtins: list[str] | None = None
    # frontier builtins seeded in addition to the classic defaults when
    # `builtins` is not explicitly given
    frontier_builtins: list[str] | None = field(
        default_factory=lambda: [
            "simple_chess",
            "mini_go_7x7",
            "hex_chess_4x4",
            "piece_drop_4x4",
            "go_lines_5x5",
        ]
    )
    max_candidates: int | None = None
    min_full_seconds: float = 6.0
    initial_full_estimate: float = 14.0
    parent_temperature: float = 0.12
    exploration_prob: float = 0.3
    # novelty-driven parent sampling and recombination
    novelty_prob: float = 0.10
    novelty_weight: float = 0.0
    coverage_prob: float = 0.10
    crossover_prob: float = 0.05
    module_crossover_prob: float = 0.5
    module_mutation_prob: float = 0.15
    # island-style subpopulations and periodic migration
    islands: int = 1
    migration_interval_s: float = 60.0
    migration_every: int | None = None
    migration_count: int = 1
    migration_mode: str = "ring"
    island_selection: str = "least_recent"
    # Pareto-front parent sampling and focused single-op local refinement
    pareto_fraction: float = 0.2
    refine_prob: float = 0.15
    # adaptive operator allocation: "bandit" uses per-operator Beta posteriors
    # with Thompson sampling over proxy/full/confirmed outcomes; "multiplicative"
    # keeps the legacy bounded multiplicative weights.
    adapt_operators: bool = True
    operator_allocation: str = "bandit"
    operator_bandit_prior: float = 1.0
    operator_confirm_weight: float = 2.0
    operator_invalid_weight: float = 0.5
    operator_reward: float = 0.25
    operator_decay: float = 0.08
    # legacy multiplicative controls (also used in operator_weight_stats audit)
    operator_weight_cap: float = 3.0
    operator_weight_floor: float = 0.35
    operator_weak_threshold: float = 0.15
    uniform_explore_prob: float = 0.10
    # boost frontier mutation operators while their mechanics/features are rare
    frontier_operator_boost: float = 2.0
    # cap the share of evaluated candidates from the reduced-profile special
    # families so classic search is not crowded out (None disables the cap)
    max_special_share: float | None = 0.30
    # diversity pressure: prefer promoting under-represented behavior bins,
    # penalise near-duplicate bins in final ranking, and reserve exploration
    # for non-square topologies
    bin_novelty_bonus: float = 0.06
    top_duplicate_penalty: float = 0.04
    target_non_square_share: float = 0.20
    topology_explore_boost: float = 2.0
    # optional post-search verification of the top special-family finalists
    verify_special_top: int = 0
    verify_special_threshold: float = DEFAULT_VERIFY_SPECIAL_THRESHOLD
    verify_special_config: EvalConfig | None = None
    # held-out confirmation of the top full candidates (all families) after
    # the search loop; uses verify config with an independent seed offset
    verify_top: int = 0
    verify_top_threshold: float = 0.0
    verify_config: EvalConfig | None = None
    # in-loop confirmation: high-scoring full candidates (>= threshold or
    # would enter the top of the archive) must pass a held-out verify pass
    # before entering the archive / becoming parents (CLI enables this by
    # default; programmatic/tiny runs keep it opt-in)
    confirm_in_loop: bool = False
    confirm_threshold: float = DEFAULT_CONFIRM_THRESHOLD
    confirm_archive_top: int = 5
    confirm_config: EvalConfig | None = None
    max_complexity_score: int = 12
    workers: int = 1
    cache_path: str | None = None
    # optional calibrated profiles for special families reached by mutation;
    # None falls back to proxy_config/full_config (handy for tiny tests)
    go_proxy_config: EvalConfig | None = None
    go_full_config: EvalConfig | None = None
    piece_proxy_config: EvalConfig | None = None
    piece_full_config: EvalConfig | None = None
    go_confirm_config: EvalConfig | None = None
    piece_confirm_config: EvalConfig | None = None


def record_key(rec: dict[str, Any]) -> str:
    """Primary search identity of an evaluation record."""
    return str(rec.get("program_hash") or "")


def builtin_program(program: dict[str, Any]) -> dict[str, Any]:
    return canonicalize_program_for_search(program)


def default_builtin_names() -> list[str]:
    """Classic builtins used as default search seeds (no Go/piece builtins)."""
    return [
        name
        for name, prog in BUILTINS.items()
        if not (prog.get("setup") or {}).get("pieces")
        and (prog.get("setup") or {}).get("mode") != "go"
    ]


def _program_diff_view(program: dict[str, Any]) -> dict[str, Any]:
    p = canonical_program(program)
    board = p.get("board") or {}
    setup = p.get("setup") or {}
    players = p.get("players") or []
    s0 = players[0] if players else {}
    s1 = players[1] if len(players) > 1 else {}
    view: dict[str, Any] = {
        "width": board.get("width"),
        "height": board.get("height"),
        "blocked": list(board.get("blocked", [])),
        "mode": setup.get("mode"),
        "initial": setup.get("initial"),
        "pie_rule": bool(setup.get("pie_rule", False)),
        "win_type": s0.get("win_type"),
        "k": s0.get("k"),
        "directions": list(s0.get("directions", [])),
        "misere": bool(s0.get("misere", False)),
        "placement": s0.get("placement"),
        "movement": s0.get("movement"),
        "capture": s0.get("capture"),
        "max_turns": setup.get("max_turns"),
        "komi": setup.get("komi"),
        "ko_rule": setup.get("ko_rule"),
        "allow_suicide": bool(setup.get("allow_suicide", False)),
        "passes_to_end": setup.get("passes_to_end"),
        "royal_check": bool(setup.get("royal_check", False)),
        "pieces": setup.get("pieces", []),
        "initial_pieces": setup.get("initial_pieces", []),
    }
    if s0 != s1:
        view["p0_rules"] = s0
        view["p1_rules"] = s1
    return view


def _diff_programs(parent: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    a = _program_diff_view(parent)
    b = _program_diff_view(child)
    out: dict[str, Any] = {}
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out[k] = [a.get(k), b.get(k)]
    return out


def _record_family(rec: dict[str, Any]) -> str:
    program = rec.get("program")
    return program_family(program) if isinstance(program, dict) else "classic"


def parse_budget(text: str | float | int) -> float:
    """Parse budgets like '90s', '10m', '2h' or plain seconds."""
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().lower()
    if not s:
        raise ValueError("empty budget")
    mult = 1.0
    if s[-1] == "s":
        s = s[:-1]
    elif s[-1] == "m":
        mult = 60.0
        s = s[:-1]
    elif s[-1] == "h":
        mult = 3600.0
        s = s[:-1]
    return float(s) * mult


@dataclass
class Island:
    id: int
    archive: Archive = field(default_factory=Archive)
    proxy_by_hash: dict[str, dict[str, Any]] = field(default_factory=dict)
    bin_counts: dict[str, int] = field(default_factory=dict)
    operator_weights: dict[str, float] = field(default_factory=dict)
    operator_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    inflight: int = 0
    last_evaluated_at: float = 0.0
    migrations_in: int = 0
    migrations_out: int = 0
    immigrants: list[dict[str, Any]] = field(default_factory=list)
    proxy_count: int = 0
    full_count: int = 0
    confirmed_count: int = 0


def run_search(
    out_dir: str,
    cfg: SearchConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    cfg = cfg or SearchConfig()
    workers = max(1, int(cfg.workers))
    store = RunStore(out_dir)
    store.set_meta("search_config", asdict(cfg))
    store.set_meta("last_started_at", time.time())
    known = store.known_hashes()
    n_islands = max(1, int(cfg.islands))
    existing_all = store.records(valid_only=True)

    def _sym_dedup_key(prog: dict[str, Any] | None) -> str | None:
        if not isinstance(prog, dict):
            return None
        board = prog.get("board") or {}
        setup = prog.get("setup") or {}
        if str(board.get("topology", "square") or "square") != "square":
            return None
        if setup.get("mode") in ("go", "pieces") or setup.get("pieces"):
            return symmetry_key(prog)
        return None

    symmetry_known: set[str] = set()
    for _rec in existing_all:
        _key = _sym_dedup_key(_rec.get("program"))
        if _key is not None:
            symmetry_known.add(_key)
    feature_counts, valid_program_count = compute_feature_counts(existing_all)
    loaded_weights = store.get_meta("operator_weights", {}) or {}
    loaded_island_weights = store.get_meta("island_operator_weights", {}) or {}
    loaded_stats = store.get_meta("operator_stats", {}) or {}
    loaded_island_stats = store.get_meta("island_operator_stats", {}) or {}

    def _stored_island(h: str) -> int:
        if n_islands <= 1:
            return 0
        lin = store.lineage(h)
        if lin:
            mut = lin.get("mutation") or {}
            raw = mut.get("island")
            if isinstance(raw, int) and 0 <= raw < n_islands:
                return raw
        try:
            return int(str(h)[:8], 16) % n_islands
        except Exception:
            return 0

    record_island: dict[str, int] = {}
    for rec in existing_all:
        h = record_key(rec)
        record_island[h] = int(record_island.get(h, _stored_island(h)))
    islands: list[Island] = []
    for idx in range(n_islands):
        hist = [rec for rec in existing_all if record_island.get(record_key(rec), 0) == idx]
        isl = Island(id=idx, archive=Archive(history=hist))
        raw_w = loaded_island_weights.get(str(idx), loaded_island_weights.get(idx)) if isinstance(loaded_island_weights, dict) else None
        isl.operator_weights = {
            str(k): float(v)
            for k, v in (raw_w if isinstance(raw_w, dict) and raw_w else loaded_weights).items()
        }
        raw_stats = (
            loaded_island_stats.get(str(idx), loaded_island_stats.get(idx))
            if isinstance(loaded_island_stats, dict)
            else None
        )
        source_stats = raw_stats if isinstance(raw_stats, dict) and raw_stats else loaded_stats
        if isinstance(source_stats, dict):
            isl.operator_stats = {
                str(k): _normalize_operator_stat(v)
                for k, v in source_stats.items()
            }
        islands.append(isl)

    counted_valid: set[str] = set()
    verified_init = store.records(fidelity="verified", valid_only=True)
    verified_hashes_init = {record_key(r) for r in verified_init}
    for rec in store.records(fidelity="full", valid_only=True):
        h = record_key(rec)
        known.add(h)
        if h in verified_hashes_init:
            continue  # confirmed record below takes precedence
        status = str((rec.get("confirmation") or {}).get("status", ""))
        if status in ("pending", "failed", "unconfirmed"):
            # never let an unconfirmed/lucky full score become a parent
            isl = islands[record_island.get(h, 0)]
            isl.full_count += 1
            continue
        isl = islands[record_island.get(h, 0)]
        isl.archive.add(rec)
        isl.archive.observe(rec)
        isl.full_count += 1
    for rec in verified_init:
        h = record_key(rec)
        known.add(h)
        isl = islands[record_island.get(h, 0)]
        isl.archive.add(rec)
        isl.archive.observe(rec)
        isl.full_count += 1
        isl.confirmed_count += 1
    for rec in store.records(fidelity="proxy", valid_only=True):
        h = record_key(rec)
        known.add(h)
        isl = islands[record_island.get(h, 0)]
        isl.proxy_by_hash[h] = rec
        isl.archive.observe(rec)
        isl.proxy_count += 1
    for rec in existing_all:
        rh = record_key(rec)
        if rh in counted_valid:
            continue
        counted_valid.add(rh)
        isl = islands[record_island.get(rh, 0)]
        key = archive_key(rec)
        isl.bin_counts[key] = isl.bin_counts.get(key, 0) + 1
    migration_history: list[dict[str, Any]] = list(store.get_meta("island_migrations", []) or [])
    for m in migration_history:
        try:
            src_i, tgt_i = int(m.get("from", 0)), int(m.get("to", 0))
            if 0 <= src_i < n_islands and 0 <= tgt_i < n_islands:
                islands[src_i].migrations_out += 1
                islands[tgt_i].migrations_in += 1
        except Exception:
            pass
    full_durations: list[float] = []
    full_durations_by_family: dict[str, list[float]] = {}
    for rec in store.records(fidelity="full"):
        d = rec.get("duration_s")
        if d:
            dur = float(d)
            full_durations.append(dur)
            full_durations_by_family.setdefault(_record_family(rec), []).append(dur)
    confirm_durations_by_family: dict[str, list[float]] = {}
    for rec in store.records(fidelity="verified"):
        d = rec.get("duration_s")
        if d:
            confirm_durations_by_family.setdefault(_record_family(rec), []).append(
                float(d)
            )

    rng = np.random.default_rng(cfg.seed + 1009 * store.count())
    family_eval_counts = {"classic": 0, "go": 0, "pieces": 0}
    topology_eval_counts = {"square": 0, "hex": 0, "graph": 0}
    seen_family_hashes: set[str] = set()
    for rec in store.records(valid_only=True):
        h_rec = record_key(rec)
        if h_rec in seen_family_hashes:
            continue
        seen_family_hashes.add(h_rec)
        fam_rec = _record_family(rec)
        if fam_rec in family_eval_counts:
            family_eval_counts[fam_rec] += 1
        topo_rec = str(
            ((rec.get("program") or {}).get("board") or {}).get("topology", "square")
            or "square"
        )
        if topo_rec in topology_eval_counts:
            topology_eval_counts[topo_rec] += 1
    t_start = time.time()
    deadline = t_start + max(0.0, cfg.budget_seconds)
    counters = {
        "proxy": 0,
        "full": 0,
        "promoted": 0,
        "verified": 0,
        "confirm_queued": 0,
        "cache_hits": 0,
        "novelty_parents": 0,
        "crossovers": 0,
        "migrations": 0,
        "coverage_parents": 0,
    }
    model_dir = os.path.join(out_dir, "models")
    confirm_model_dir = os.path.join(model_dir, "verified")
    default_confirm_cfg: EvalConfig | None = None
    cache = EvalCache(cfg.cache_path) if cfg.cache_path else None
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else SyncExecutor()
    inflight: dict[Future, dict[str, Any]] = {}
    pending: list[tuple[int, dict[str, Any]]] = []
    pending_confirmation: dict[str, dict[str, Any]] = {}
    proposal_meta: dict[str, dict[str, Any]] = {}
    operator_weights: dict[str, float] = islands[0].operator_weights

    def remaining() -> float:
        return deadline - time.time()

    def est_full(family: str | None = None) -> float:
        if family is not None:
            ds = full_durations_by_family.get(family, [])
            if ds:
                return max(cfg.min_full_seconds, float(np.mean(ds[-5:])))
            if family in ("go", "pieces"):
                return min(90.0, max(25.0, cfg.initial_full_estimate * 4.0))
        if full_durations:
            return max(cfg.min_full_seconds, float(np.mean(full_durations[-5:])))
        return cfg.initial_full_estimate

    def est_confirm(family: str | None = None) -> float:
        if family is not None:
            ds = confirm_durations_by_family.get(family, [])
            if ds:
                return max(cfg.min_full_seconds, float(np.mean(ds[-3:])))
            if family in ("go", "pieces"):
                # never trust a short tiny-profile sample; full verify runs on
                # reduced-family rulesets are much heavier than their full eval
                return max(cfg.min_full_seconds, max(25.0, est_full(family)) * 7.0)
            return max(cfg.min_full_seconds, est_full(family) * 3.0)
        return max(cfg.min_full_seconds, est_full(family) * 3.0)

    def get_confirm_config(family: str) -> EvalConfig:
        nonlocal default_confirm_cfg
        if family == "go" and cfg.go_confirm_config is not None:
            return cfg.go_confirm_config
        if family == "pieces" and cfg.piece_confirm_config is not None:
            return cfg.piece_confirm_config
        if cfg.confirm_config is not None:
            return cfg.confirm_config
        if default_confirm_cfg is None:
            default_confirm_cfg = verify_config(seed_base=int(cfg.seed) + 2000)
        return default_confirm_cfg

    def family_config(family: str, fidelity: str) -> EvalConfig:
        if fidelity == "verified":
            return get_confirm_config(family)
        if family == "go":
            special = cfg.go_proxy_config if fidelity == "proxy" else cfg.go_full_config
        elif family == "pieces":
            special = cfg.piece_proxy_config if fidelity == "proxy" else cfg.piece_full_config
        else:
            special = None
        if special is not None:
            return special
        return cfg.proxy_config if fidelity == "proxy" else cfg.full_config

    def log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    def _reward_ops(ops: list[str], valid: bool, score_v: float, island: Island) -> None:
        if cfg.operator_allocation == "bandit":
            return
        if not cfg.adapt_operators or not ops:
            return
        weights = island.operator_weights
        if valid and score_v >= float(cfg.promote_threshold):
            for op in ops:
                w = weights.get(str(op), 1.0)
                weights[str(op)] = min(
                    float(cfg.operator_weight_cap),
                    w * (1.0 + cfg.operator_reward),
                )
        elif not valid or score_v < float(cfg.operator_weak_threshold):
            for op in ops:
                w = weights.get(str(op), 1.0)
                weights[str(op)] = max(
                    float(cfg.operator_weight_floor),
                    w * (1.0 - cfg.operator_decay),
                )

    def _proxy_decay(ops: list[str], island: Island) -> None:
        if cfg.operator_allocation == "bandit" or not cfg.adapt_operators:
            return
        weights = island.operator_weights
        for op in ops:
            w = weights.get(str(op), 1.0)
            weights[str(op)] = max(
                float(cfg.operator_weight_floor), w * 0.995
            )

    def _observe_ops(
        ops: list[str],
        fidelity: str,
        valid: bool,
        score_v: float,
        island: Island,
    ) -> None:
        if not cfg.adapt_operators or cfg.operator_allocation != "bandit" or not ops:
            return
        threshold = float(cfg.promote_threshold)
        confirm_weight = max(0.0, float(cfg.operator_confirm_weight))
        invalid_weight = max(0.0, float(cfg.operator_invalid_weight))
        for op in dict.fromkeys(str(o) for o in ops):
            stat = island.operator_stats.setdefault(op, _new_operator_stat())
            if fidelity == "proxy":
                stat["attempts"] += 1
                if valid:
                    stat["valid"] += 1
                else:
                    stat["failures"] += invalid_weight
            elif fidelity == "full":
                stat["full"] += 1
                stat["full_score_sum"] += float(score_v)
                if valid:
                    stat["full_valid"] += 1
                    if score_v >= threshold:
                        stat["full_good"] += 1
                        stat["successes"] += 1.0
                    else:
                        stat["failures"] += 1.0
                else:
                    stat["failures"] += invalid_weight
            elif fidelity == "verified":
                stat["confirmed"] += 1
                stat["confirmed_score_sum"] += float(score_v)
                if valid:
                    stat["confirmed_valid"] += 1
                    if score_v >= threshold:
                        stat["confirmed_good"] += 1
                        stat["successes"] += confirm_weight
                    else:
                        stat["failures"] += confirm_weight
                else:
                    stat["failures"] += confirm_weight * invalid_weight

    def _sample_operator_weights(island: Island) -> dict[str, float]:
        prior = max(1e-6, float(cfg.operator_bandit_prior))
        names = list(OPERATOR_NAMES)
        for op in island.operator_stats:
            if op not in names:
                names.append(op)
        weights: dict[str, float] = {}
        for op in names:
            st = island.operator_stats.get(op)
            if st is None:
                weights[op] = float(rng.beta(prior, prior))
            else:
                alpha = prior + float(st.get("successes", 0.0))
                beta = prior + float(st.get("failures", 0.0))
                weights[op] = float(rng.beta(alpha, beta))
        return weights

    def _needs_confirmation(score_v: float, island: Island) -> bool:
        if score_v >= float(cfg.confirm_threshold):
            return True
        # do not waste expensive confirmation on obviously weak results while
        # the archive is still filling; top-archive candidates must clear the
        # promotion floor
        if score_v < float(cfg.promote_threshold):
            return False
        top_n = max(1, int(cfg.confirm_archive_top))
        top = island.archive.top[:top_n]
        if len(top) < top_n:
            return True
        return bool(top) and score_v > float(top[-1].get("score", 0.0))

    def handle_result(task: dict[str, Any], raw: dict[str, Any], from_cache: bool) -> dict[str, Any]:
        nonlocal valid_program_count
        rec = raw
        h = task["hash"]
        fidelity = task["fidelity"]
        eval_cfg = task["config"]
        fp = task["fingerprint"]
        fam = task.get("family", "classic")
        island_id = int(task.get("island", 0))
        island = islands[island_id]
        task_model_dir = task.get("model_dir")
        island.inflight = max(0, island.inflight - 1)
        island.last_evaluated_at = time.time()
        record_island[h] = island_id
        if from_cache:
            counters["cache_hits"] += 1
            rec["cache_hit"] = True
            rec["duration_s"] = 0.0
            if fidelity in ("full", "verified") and cache is not None and task_model_dir:
                cache.restore_models(fp, h, task_model_dir, eval_cfg.seeds)
            tag = "cached"
        else:
            tag = f"{rec.get('duration_s', 0.0)}s"
            if cache is not None:
                cache.put(fp, h, rec)
                if fidelity in ("full", "verified") and task_model_dir:
                    cache.store_models(fp, h, task_model_dir, eval_cfg.seeds)
            if fidelity == "full":
                dur = float(rec.get("duration_s", 0.0))
                full_durations.append(dur)
                full_durations_by_family.setdefault(fam, []).append(dur)
            elif fidelity == "verified":
                dur = float(rec.get("duration_s", 0.0))
                confirm_durations_by_family.setdefault(fam, []).append(dur)
        if not rec.get("program_hash"):
            rec["program_hash"] = h
        mut = task.get("mutation") or {}
        ops = [str(op) for op in (mut.get("ops") or [])]

        # ---- in-loop confirmation routing ---------------------------------
        confirm_pending = False
        full_meta: dict[str, Any] = {}
        if fidelity == "full":
            if rec.get("valid"):
                score_v = float(rec.get("score", 0.0))
                if cfg.confirm_in_loop:
                    needs = _needs_confirmation(score_v, island)
                    if needs and remaining() >= est_confirm(fam) * 1.15:
                        rec["confirmation"] = {
                            "status": "pending",
                            "full_score": score_v,
                        }
                        pending_confirmation[h] = {
                            "full_score": score_v,
                            "ops": ops,
                            "island": island_id,
                        }
                        confirm_pending = True
                    elif needs:
                        rec["confirmation"] = {
                            "status": "unconfirmed",
                            "full_score": score_v,
                            "reason": "budget",
                        }
                    else:
                        rec["confirmation"] = {
                            "status": "not_required",
                            "full_score": score_v,
                        }
                else:
                    rec["confirmation"] = {
                        "status": "not_required",
                        "full_score": score_v,
                    }
            store.save_record(
                rec,
                parent_hash=task.get("parent_hash"),
                mutation=task.get("mutation"),
            )
        elif fidelity == "verified":
            full_meta = pending_confirmation.pop(h, {})
            if not full_meta:
                stored_full = store.record_for(h, fidelity="full")
                if stored_full is not None:
                    full_meta = {
                        "full_score": float(stored_full.get("score", 0.0)),
                        "ops": ops,
                        "island": island_id,
                    }
            full_score = float(full_meta.get("full_score", rec.get("score", 0.0)))
            confirmed = bool(rec.get("valid"))
            confirmed_score = float(rec.get("score", 0.0)) if confirmed else None
            rec["confirmation"] = {
                "status": "confirmed" if confirmed else "failed",
                "full_score": full_score,
                "confirmed_score": confirmed_score,
                "delta": (
                    round(float(confirmed_score) - full_score, 6)
                    if confirmed_score is not None
                    else None
                ),
                "in_loop": True,
            }
            rec["verification"] = {
                "full_score": full_score,
                "full_rank": None,
                "verified_score": confirmed_score or 0.0,
                "verified_rank": None,
                "delta": rec["confirmation"]["delta"],
                "in_loop": True,
            }
            store.save_record(rec)
            store.update_record(
                h,
                "full",
                {"confirmation": dict(rec["confirmation"])},
            )
            # Demote/evict any previous incumbent for this hash before adding
            # the confirmed result (its score, not the lucky full score, is used).
            island.archive.remove(h)
            if confirmed:
                island.archive.observe(rec)
                if island.archive.add(rec):
                    counters["promoted"] += 1
            full_ops = [str(op) for op in (full_meta.get("ops") or ops)]
            _observe_ops(
                full_ops,
                "verified",
                bool(rec.get("valid")),
                float(rec.get("score", 0.0)),
                island,
            )
            _reward_ops(full_ops, confirmed, float(confirmed_score or 0.0), island)
        else:
            store.save_record(rec)
        known.add(h)
        _skey = _sym_dedup_key(rec.get("program"))
        if _skey is not None:
            symmetry_known.add(_skey)
        if rec.get("valid"):
            island.archive.observe(rec)
        if fidelity in ("proxy", "full"):
            _observe_ops(
                ops,
                fidelity,
                bool(rec.get("valid")),
                float(rec.get("score", 0.0)),
                island,
            )
        if fidelity == "full" and rec.get("valid") and not confirm_pending:
            conf_status = str((rec.get("confirmation") or {}).get("status", ""))
            if conf_status == "not_required":
                _reward_ops(ops, True, float(rec.get("score", 0.0)), island)
        elif fidelity == "full" and not rec.get("valid"):
            _reward_ops(ops, False, 0.0, island)
        elif fidelity == "proxy" and ops:
            if rec.get("valid") and float(rec.get("score", 0.0)) < float(cfg.operator_weak_threshold):
                _proxy_decay(ops, island)
            elif not rec.get("valid"):
                _proxy_decay(ops, island)
        if rec.get("valid") and h not in counted_valid:
            counted_valid.add(h)
            valid_program_count += 1
            fam_rec = _record_family(rec)
            if fam_rec in family_eval_counts:
                family_eval_counts[fam_rec] += 1
            topo_rec = str(
                ((rec.get("program") or {}).get("board") or {}).get("topology", "square")
                or "square"
            )
            if topo_rec in topology_eval_counts:
                topology_eval_counts[topo_rec] += 1
            bkey = archive_key(rec)
            island.bin_counts[bkey] = island.bin_counts.get(bkey, 0) + 1
            for feat in record_features(rec):
                feature_counts[feat] = feature_counts.get(feat, 0) + 1
        if fidelity == "proxy":
            counters["proxy"] += 1
            island.proxy_count += 1
            if rec.get("valid"):
                island.proxy_by_hash[h] = rec
                pending.append((island_id, rec))
        elif fidelity == "full":
            counters["full"] += 1
            island.full_count += 1
            if rec.get("valid") and not confirm_pending:
                conf_status = str((rec.get("confirmation") or {}).get("status", ""))
                if conf_status == "not_required" and island.archive.add(rec):
                    counters["promoted"] += 1
            if confirm_pending:
                counters["confirm_queued"] += 1
                submit(
                    program_from_record(rec),
                    "verified",
                    precomputed_hash=h,
                    island_id=island_id,
                )
        else:
            counters["verified"] += 1
            island.confirmed_count += 1
        log(
            f"{fidelity:5s} {h} score={rec.get('score', 0.0):.3f} "
            f"valid={rec.get('valid')} {rec.get('summary', '')} ({tag}, "
            f"left {max(0.0, remaining()):.0f}s)"
        )
        return rec

    def submit(
        program: dict[str, Any],
        fidelity: str,
        parent_hash: str | None = None,
        mutation: dict[str, Any] | None = None,
        precomputed_hash: str | None = None,
        island_id: int | None = None,
    ) -> tuple[Future, dict[str, Any]]:
        prog = canonical_program(program)
        h = precomputed_hash or program_hash(prog)
        known.add(h)
        _skey = _sym_dedup_key(prog)
        if _skey is not None:
            symmetry_known.add(_skey)
        family = program_family(prog)
        eval_cfg = family_config(family, fidelity)
        fp = config_fingerprint(eval_cfg)
        iid = 0 if island_id is None else int(island_id)
        if n_islands > 1 and mutation is not None:
            mutation = {**mutation, "island": iid}
        task_model_dir = (
            model_dir
            if fidelity == "full"
            else (confirm_model_dir if fidelity == "verified" else None)
        )
        task = {
            "program": prog,
            "hash": h,
            "fidelity": fidelity,
            "family": family,
            "fingerprint": fp,
            "parent_hash": parent_hash,
            "mutation": mutation,
            "config": eval_cfg,
            "island": iid,
            "model_dir": task_model_dir,
        }
        fut: Future | None = None
        if cache is not None:
            cached = cache.get(fp, h, fidelity)
            if cached is not None:
                fut = Future()
                fut.set_result({"record": cached, "from_cache": True})
        if fut is None:
            payload = {
                "program": prog,
                "config": eval_cfg.to_dict(),
                "model_dir": task_model_dir,
            }
            fut = executor.submit(evaluate_worker, payload)
        if fidelity == "proxy" and (parent_hash is not None or mutation is not None):
            proposal_meta[h] = {
                "parent_hash": parent_hash,
                "mutation": mutation,
                "island": iid,
            }
        islands[iid].inflight += 1
        inflight[fut] = task
        return fut, task

    def process_future(fut: Future) -> dict[str, Any]:
        task = inflight.pop(fut)
        try:
            out = fut.result()
            if isinstance(out, dict) and "record" in out and "from_cache" in out:
                raw, from_cache = out["record"], bool(out.get("from_cache"))
            else:
                raw, from_cache = out, False
        except BaseException as exc:
            raw = error_record(
                task["config"].to_dict(), exc, program=task.get("program")
            )
            raw["duration_s"] = 0.0
            from_cache = False
        return handle_result(task, raw, from_cache)

    def family_cap_ok(prog: dict[str, Any]) -> bool:
        cap = cfg.max_special_share
        if cap is None or cap < 0.0 or cap >= 1.0:
            return True
        fam = program_family(prog)
        if fam == "classic":
            return True
        total = sum(family_eval_counts.values())
        if total < 10:
            return True
        special = family_eval_counts["go"] + family_eval_counts["pieces"]
        total_after = total + 1
        if (special + 1) / total_after > float(cap) + 1e-9:
            return False
        # Reserve half of the special quota per family so one of Go/pieces
        # cannot crowd the other out of the exploration budget.
        own_cap = float(cap) / 2.0
        own_count = family_eval_counts.get(fam, 0)
        return (own_count + 1) / total_after <= own_cap + 1e-9

    def propose_candidate(island: Island) -> tuple[dict[str, Any], str, str | None, dict[str, Any]] | None:
        for _ in range(25):
            archive_entries = island.archive.entries()
            entries = list(archive_entries) if archive_entries else list(island.proxy_by_hash.values())
            if island.immigrants:
                by_h = {record_key(e): e for e in entries}
                for imm in island.immigrants:
                    by_h.setdefault(record_key(imm), imm)
                entries = list(by_h.values())
            do_restart = (not entries) or rng.random() < cfg.restart_prob
            parent_rec: dict[str, Any] | None = None
            local = False
            if not do_restart:
                local = rng.random() < cfg.refine_prob
                if local:
                    # Local refinement: pick from the Pareto front (or archive top)
                    # and apply a single focused operator.
                    front = island.archive.front_entries() if archive_entries else []
                    pool = front or entries
                    pool = sorted(
                        pool, key=lambda r: r.get("score", 0.0), reverse=True
                    )[: max(1, min(8, len(pool)))]
                    parent_rec = pool[int(rng.integers(len(pool)))]
                elif rng.random() < cfg.novelty_prob:
                    # Behavior-space novelty pick: favor parents far from what
                    # has already been evaluated.
                    weights = np.array(
                        [max(1e-6, island.archive.novelty(e)) for e in entries],
                        dtype=float,
                    )
                    probs = weights / weights.sum()
                    parent_rec = entries[int(rng.choice(len(entries), p=probs))]
                    counters["novelty_parents"] += 1
                elif rng.random() < cfg.coverage_prob:
                    weights = np.array(
                        [
                            max(1e-6, coverage_rarity(e, feature_counts))
                            for e in entries
                        ],
                        dtype=float,
                    )
                    probs = weights / weights.sum()
                    parent_rec = entries[int(rng.choice(len(entries), p=probs))]
                    counters["coverage_parents"] += 1
                elif rng.random() < cfg.exploration_prob:
                    # novelty-weighted pick across all archive bins (or the proxy pool
                    # before full incumbents exist): rarer behavioral bins are favoured.
                    weights = np.array(
                        [
                            1.0 / math.sqrt(1.0 + island.bin_counts.get(archive_key(e), 0))
                            for e in entries
                        ],
                        dtype=float,
                    )
                    probs = weights / weights.sum()
                    parent_rec = entries[int(rng.choice(len(entries), p=probs))]
                elif archive_entries and rng.random() < cfg.pareto_fraction:
                    # Pareto parent selection: draw from the non-dominated front
                    # so different criteria trade-offs keep contributing.
                    front = island.archive.front_entries() or archive_entries
                    parent_rec = front[int(rng.integers(len(front)))]
                else:
                    exploit_entries = entries
                    if not archive_entries:
                        exploit_entries = sorted(
                            entries, key=lambda r: r.get("score", 0.0), reverse=True
                        )[:20]
                    scores = np.array(
                        [
                            float(e.get("score", 0.0))
                            + float(cfg.novelty_weight) * island.archive.novelty(e)
                            for e in exploit_entries
                        ],
                        dtype=float,
                    )
                    z = (scores - scores.max()) / max(1e-6, cfg.parent_temperature)
                    probs = np.exp(z)
                    probs /= probs.sum()
                    parent_rec = exploit_entries[int(rng.choice(len(exploit_entries), p=probs))]
            if parent_rec is None:
                cand_prog = canonicalize_program_for_search(random_program(rng))
                if cfg.max_complexity_score is not None and cfg.max_complexity_score >= 0:
                    if program_complexity(cand_prog)["score"] > cfg.max_complexity_score:
                        continue
                if not program_quick_viable(cand_prog):
                    continue
                if not family_cap_ok(cand_prog):
                    continue
                ph: str | None = None
                mut: dict[str, Any] = {"type": "random"}
            else:
                parent_prog = program_from_record(parent_rec)
                if (
                    len(entries) > 1
                    and not local
                    and rng.random() < float(cfg.crossover_prob)
                ):
                    parent_family = program_family(parent_prog)
                    all_mates = [
                        e
                        for e in entries
                        if record_key(e) != record_key(parent_rec)
                    ]
                    crossed = None
                    mate = None
                    cross_kind = "crossover"
                    if all_mates and rng.random() < float(cfg.module_crossover_prob):
                        mate = all_mates[int(rng.integers(len(all_mates)))]
                        crossed = propose_program_module_recombination(
                            parent_prog,
                            program_from_record(mate),
                            rng,
                            max_complexity_score=cfg.max_complexity_score,
                        )
                        if crossed is not None:
                            cross_kind = "module_crossover"
                    if crossed is None:
                        mates = [
                            e
                            for e in all_mates
                            if program_family(program_from_record(e)) == parent_family
                        ]
                        if mates:
                            mate = mates[int(rng.integers(len(mates)))]
                            crossed = propose_program_recombination(
                                parent_prog,
                                program_from_record(mate),
                                rng,
                                max_complexity_score=cfg.max_complexity_score,
                            )
                    if crossed is not None and mate is not None:
                        ch = program_hash(crossed)
                        c_sym = _sym_dedup_key(crossed)
                        if (
                            ch not in known
                            and (c_sym is None or c_sym not in symmetry_known)
                            and family_cap_ok(crossed)
                        ):
                            counters["crossovers"] += 1
                            return (
                                crossed,
                                ch,
                                record_key(parent_rec),
                                {
                                    "type": cross_kind,
                                    "ops": ["crossover"],
                                    "parent2_hash": record_key(mate),
                                },
                            )
                if cfg.adapt_operators and cfg.operator_allocation == "bandit":
                    use_weights = _sample_operator_weights(island)
                else:
                    use_weights = (
                        dict(island.operator_weights) if cfg.adapt_operators else {}
                    )
                if rng.random() < float(cfg.uniform_explore_prob):
                    use_weights = {}
                topo_total = sum(topology_eval_counts.values())
                if topo_total >= 10 and float(cfg.topology_explore_boost) > 0:
                    non_square = (
                        topology_eval_counts["hex"] + topology_eval_counts["graph"]
                    )
                    if non_square / topo_total < float(cfg.target_non_square_share):
                        boost = float(cfg.topology_explore_boost)
                        use_weights["topology"] = (
                            float(use_weights.get("topology", 1.0)) * boost
                        )
                    graph_share = topology_eval_counts["graph"] / topo_total
                    if graph_share < 0.08:
                        boost = float(cfg.topology_explore_boost)
                        for op_name in ("graph_edges", "graph_terminals"):
                            use_weights[op_name] = (
                                float(use_weights.get(op_name, 1.0)) * boost
                            )
                if float(cfg.frontier_operator_boost) > 1.0:
                    n_programs = max(1, int(valid_program_count))
                    for feat, op_names, target_share in _FRONTIER_FEATURE_TARGETS:
                        threshold = max(2, int(math.ceil(target_share * n_programs)))
                        if feature_counts.get(feat, 0) >= threshold:
                            continue
                        boost = float(cfg.frontier_operator_boost)
                        for op_name in op_names:
                            use_weights[op_name] = (
                                float(use_weights.get(op_name, 1.0)) * boost
                            )
                if not use_weights:
                    use_weights = None
                res = propose_program_mutation(
                    parent_prog,
                    rng,
                    operator_weights=use_weights,
                    n_ops=1 if local else None,
                    max_complexity_score=cfg.max_complexity_score,
                    module_mutation_prob=float(cfg.module_mutation_prob),
                )
                if res is None:
                    continue
                cand_prog, ops_used = res
                if not family_cap_ok(cand_prog):
                    continue
                ph = record_key(parent_rec)
                mut = {
                    "type": "refine" if local else "mutate",
                    "ops": ops_used,
                    "changed": _diff_programs(parent_prog, cand_prog),
                }
            h = program_hash(cand_prog)
            c_sym = _sym_dedup_key(cand_prog)
            if h in known or (c_sym is not None and c_sym in symmetry_known):
                continue
            return cand_prog, h, ph, mut
        return None

    try:
        # ---- seed with builtins -----------------------------------------
        if cfg.builtins is not None:
            builtin_names = list(cfg.builtins)
        else:
            builtin_names = list(default_builtin_names())
            for extra_name in cfg.frontier_builtins or []:
                if extra_name in BUILTINS and extra_name not in builtin_names:
                    builtin_names.append(extra_name)
        seed_records: list[dict[str, Any]] = []
        seed_futures: list[Future] = []
        for idx, name in enumerate(builtin_names):
            if remaining() <= 0 and (seed_records or seed_futures):
                break
            prog = builtin_program(BUILTINS[name])
            h = program_hash(prog)
            if store.has(h, "proxy"):
                rec = store.record_for(h, "proxy")
                if rec is not None:
                    seed_records.append(rec)
                    record_island.setdefault(h, idx % n_islands if h not in record_island else record_island[h])
                continue
            iid = idx % n_islands
            fut, _task = submit(
                prog, "proxy", mutation={"type": "seed"}, island_id=iid
            )
            seed_futures.append(fut)
        if seed_futures:
            wait(seed_futures, return_when=ALL_COMPLETED)
            for fut in seed_futures:
                if fut in inflight:
                    seed_records.append(process_future(fut))

        valid_by_island: dict[int, list[dict[str, Any]]] = {isl.id: [] for isl in islands}
        for rec in seed_records:
            if not (rec.get("valid") and rec.get("fidelity") == "proxy"):
                continue
            h = record_key(rec)
            iid = record_island.get(h)
            if iid is None:
                iid = _stored_island(h)
                record_island[h] = iid
            valid_by_island.setdefault(iid, []).append(rec)
        for isl in islands:
            valid_seeds = sorted(
                valid_by_island.get(isl.id, []),
                key=lambda r: r.get("score", 0.0),
                reverse=True,
            )
            for rec in valid_seeds[: cfg.seed_full_top]:
                if remaining() < est_full() * 0.7:
                    break
                h = record_key(rec)
                if store.has(h, "full"):
                    cached_full = store.record_for(h, "full")
                    if cached_full is not None:
                        cached_isl = islands[record_island.get(h, isl.id)]
                        cached_isl.archive.add(cached_full)
                    continue
                submit(
                    program_from_record(rec),
                    "full",
                    precomputed_hash=h,
                    mutation={"type": "seed"},
                    island_id=isl.id,
                )
        if inflight:
            wait(list(inflight.keys()), return_when=ALL_COMPLETED)
            for fut in list(inflight.keys()):
                process_future(fut)

        # ---- evolution loop ---------------------------------------------
        started = 0
        last_migration_time = t_start
        last_migration_eval = 0
        last_migrated_at: dict[str, float] = {}

        def choose_island() -> Island:
            if n_islands == 1:
                return islands[0]
            if cfg.island_selection == "uniform":
                return islands[int(rng.integers(n_islands))]
            return min(
                islands,
                key=lambda isl: (isl.inflight, isl.last_evaluated_at, isl.id),
            )

        def maybe_migrate() -> None:
            nonlocal last_migration_time, last_migration_eval
            if n_islands <= 1:
                return
            now = time.time()
            due_time = (now - last_migration_time) >= max(0.0, float(cfg.migration_interval_s))
            due_eval = (
                cfg.migration_every is not None
                and (started - last_migration_eval) >= max(1, int(cfg.migration_every))
            )
            if not (due_time or due_eval):
                return
            moved = 0
            cooldown = max(1.0, float(cfg.migration_interval_s))
            for src in islands:
                entries = src.archive.entries()
                if not entries:
                    continue
                picks: list[dict[str, Any]] = []
                top = max(entries, key=lambda r: float(r.get("score", 0.0)))
                picks.append(top)
                if int(cfg.migration_count) > 1:
                    others = [e for e in entries if record_key(e) != record_key(top)]
                    if others:
                        picks.append(max(others, key=lambda e: src.archive.novelty(e)))
                if len(picks) < int(cfg.migration_count):
                    for e in sorted(entries, key=lambda r: float(r.get("score", 0.0)), reverse=True):
                        if all(record_key(e) != record_key(p) for p in picks):
                            picks.append(e)
                        if len(picks) >= int(cfg.migration_count):
                            break
                for rec in picks[: max(1, int(cfg.migration_count))]:
                    h = record_key(rec)
                    if h in last_migrated_at and now - last_migrated_at[h] < cooldown:
                        continue
                    if cfg.migration_mode == "ring":
                        tgt_id = (src.id + 1) % n_islands
                    else:
                        tgt_id = int(rng.integers(n_islands - 1))
                        if tgt_id >= src.id:
                            tgt_id += 1
                    if tgt_id == src.id:
                        continue
                    tgt = islands[tgt_id]
                    tgt.archive.observe(rec)
                    tgt.archive.add(rec)
                    if all(record_key(imm) != h for imm in tgt.immigrants):
                        tgt.immigrants.append(rec)
                        if len(tgt.immigrants) > 16:
                            tgt.immigrants = tgt.immigrants[-16:]
                    src.migrations_out += 1
                    tgt.migrations_in += 1
                    last_migrated_at[h] = now
                    migration_history.append(
                        {"from": src.id, "to": tgt_id, "hash": h, "time": now}
                    )
                    counters["migrations"] = int(counters.get("migrations", 0)) + 1
                    moved += 1
            last_migration_time = now
            last_migration_eval = started
            if moved and progress is not None:
                log(f"migrated {moved} elite(s) across {n_islands} islands")

        while True:
            if remaining() <= 0 and not inflight:
                break
            if cfg.max_candidates is not None and started >= cfg.max_candidates and not inflight:
                break

            maybe_migrate()

            # promote the best pending proxy cohort whenever a worker slot is free
            if pending and len(inflight) < workers:
                def _promotion_rank(item: tuple[int, dict[str, Any]]) -> float:
                    p_iid, p_rec = item
                    val = float(p_rec.get("score", 0.0))
                    if cfg.bin_novelty_bonus > 0.0 and p_rec.get("valid"):
                        bkey = archive_key(p_rec)
                        cnt = islands[p_iid].bin_counts.get(bkey, 0)
                        val += float(cfg.bin_novelty_bonus) / math.sqrt(1.0 + cnt)
                    return val

                prove_iid, best = max(pending, key=_promotion_rank)
                if cfg.cohort_promotion:
                    ready = len(pending) >= max(1, int(cfg.promote_batch))
                else:
                    ready = (
                        best.get("score", 0.0) >= cfg.promote_threshold
                        or len(pending) >= cfg.promote_batch
                    )
                if ready:
                    best_prog = program_from_record(best)
                    if remaining() >= est_full(program_family(best_prog)) * 0.7:
                        pending.clear()
                        h = record_key(best)
                        if not store.has(h, "full"):
                            meta = proposal_meta.get(h, {})
                            submit(
                                best_prog,
                                "full",
                                parent_hash=meta.get("parent_hash"),
                                mutation=meta.get("mutation"),
                                precomputed_hash=h,
                                island_id=int(meta.get("island", prove_iid)),
                            )

            # fill free worker slots with fresh proxy candidates
            while (
                remaining() > 0
                and len(inflight) < workers
                and (cfg.max_candidates is None or started < cfg.max_candidates)
            ):
                target_island = choose_island()
                proposal = propose_candidate(target_island)
                if proposal is None:
                    break
                cand_prog, h, ph, mut = proposal
                started += 1
                submit(
                    cand_prog,
                    "proxy",
                    ph,
                    mut,
                    precomputed_hash=h,
                    island_id=target_island.id,
                )

            if not inflight:
                break

            timeout = 0.5 if remaining() > 0 else None
            done, _ = wait(list(inflight.keys()), timeout=timeout, return_when=FIRST_COMPLETED)
            if not done:
                if remaining() <= 0:
                    wait(list(inflight.keys()), return_when=ALL_COMPLETED)
                    done = list(inflight.keys())
                else:
                    continue
            for fut in done:
                if fut in inflight:
                    process_future(fut)
    finally:
        try:
            executor.shutdown(wait=True, cancel_futures=False)
        finally:
            if cache is not None:
                cache.close()

    store.set_meta("last_finished_at", time.time())
    merged_stats: dict[str, dict[str, Any]] = {}
    if cfg.adapt_operators:
        if cfg.operator_allocation == "bandit":
            merged_stats = _merge_operator_stats(
                [isl.operator_stats for isl in islands]
            )
            prior = max(1e-6, float(cfg.operator_bandit_prior))
            operator_weights = {
                op: operator_posterior(st, prior)[0]
                for op, st in merged_stats.items()
            }
            store.set_meta("operator_stats", merged_stats)
            store.set_meta("operator_weights", operator_weights)
            if n_islands > 1:
                store.set_meta(
                    "island_operator_stats",
                    {str(isl.id): isl.operator_stats for isl in islands},
                )
        else:
            merged_weights: dict[str, list[float]] = {}
            for isl in islands:
                for k, v in isl.operator_weights.items():
                    merged_weights.setdefault(str(k), []).append(float(v))
            operator_weights = {
                k: float(sum(vals) / max(1, len(vals)))
                for k, vals in merged_weights.items()
            }
            store.set_meta("operator_weights", operator_weights)
            if n_islands > 1:
                store.set_meta(
                    "island_operator_weights",
                    {str(isl.id): isl.operator_weights for isl in islands},
                )
    if n_islands > 1:
        store.set_meta("island_migrations", migration_history)
    verified_final = {
        record_key(r): r
        for r in store.records(fidelity="verified", valid_only=True)
    }
    full_records: list[dict[str, Any]] = []
    for r in store.records(fidelity="full", valid_only=True):
        h_r = record_key(r)
        if h_r in verified_final:
            # final ranking uses the confirmed (held-out) score
            full_records.append(verified_final[h_r])
            continue
        status = str((r.get("confirmation") or {}).get("status", ""))
        if status in ("pending", "failed", "unconfirmed"):
            continue
        full_records.append(r)
    full_bin_counts: dict[str, int] = {}
    for r in full_records:
        bk = archive_key(r)
        full_bin_counts[bk] = full_bin_counts.get(bk, 0) + 1

    def _final_rank(r: dict[str, Any]) -> float:
        val = float(r.get("score", 0.0))
        if cfg.top_duplicate_penalty > 0.0 and r.get("valid"):
            val -= float(cfg.top_duplicate_penalty) * max(
                0, full_bin_counts.get(archive_key(r), 1) - 1
            )
        return val

    best_rec: dict[str, Any] | None = None
    if full_records:
        best_rec = max(full_records, key=_final_rank)
    island_summary = []
    for isl in islands:
        entries = isl.archive.entries()
        island_summary.append(
            {
                "id": isl.id,
                "archive_bins": len(isl.archive),
                "proxy": int(isl.proxy_count),
                "full": int(isl.full_count),
                "best_score": (
                    float(max((r.get("score", 0.0) for r in entries), default=0.0))
                    if entries
                    else None
                ),
                "migrations_in": int(isl.migrations_in),
                "migrations_out": int(isl.migrations_out),
                "inflight": int(isl.inflight),
            }
        )
    total_bins = sum(len(isl.archive) for isl in islands)
    total_front = sum(len(isl.archive.front_entries()) for isl in islands)
    auto_hashes: list[str] = []
    if int(cfg.verify_special_top) > 0 or int(cfg.verify_top) > 0:
        all_full = sorted(
            store.records(fidelity="full", valid_only=True),
            key=_final_rank,
            reverse=True,
        )
        if int(cfg.verify_top) > 0:
            for r in all_full:
                if float(r.get("score", 0.0)) < float(cfg.verify_top_threshold):
                    continue
                h_v = str(r["program_hash"])
                if h_v not in auto_hashes:
                    auto_hashes.append(h_v)
                if len(auto_hashes) >= int(cfg.verify_top):
                    break
        if int(cfg.verify_special_top) > 0:
            specials = [
                r
                for r in all_full
                if _record_family(r) in ("pieces", "go")
                and float(r.get("score", 0.0)) >= float(cfg.verify_special_threshold)
            ]
            for r in specials[: int(cfg.verify_special_top)]:
                h_v = str(r["program_hash"])
                if h_v not in auto_hashes:
                    auto_hashes.append(h_v)
    result = {
        "run_dir": out_dir,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "new_evaluations": counters,
        "total_proxy": store.count("proxy"),
        "total_full": store.count("full"),
        "total_verified": store.count("verified"),
        "archive_bins": total_bins,
        "pareto_front": total_front,
        "novelty_parents": int(counters.get("novelty_parents", 0)),
        "coverage_parents": int(counters.get("coverage_parents", 0)),
        "crossovers": int(counters.get("crossovers", 0)),
        "coverage": coverage_summary(store.records(valid_only=True)),
        "islands": island_summary,
        "migrations": int(counters.get("migrations", 0)),
        "operator_weights": (
            {k: round(v, 3) for k, v in sorted(operator_weights.items())}
            if cfg.adapt_operators
            else {}
        ),
        "operator_stats": merged_stats if cfg.adapt_operators else {},
        "best": (
            {
                "hash": best_rec["program_hash"],
                "score": best_rec["score"],
                "summary": best_rec["summary"],
            }
            if best_rec
            else None
        ),
        "auto_verified": [],
    }
    store.set_meta("last_result", result)
    store.close()
    if auto_hashes:
        from .verify import verify_run

        vcfg = (
            cfg.verify_config
            or cfg.verify_special_config
            or cfg.confirm_config
            or verify_config(seed_base=int(cfg.seed) + 2000)
        )
        vres = verify_run(
            out_dir,
            top=len(auto_hashes),
            cfg=vcfg,
            workers=1,
            cache_path=cfg.cache_path,
            progress=log,
            hashes=auto_hashes,
        )
        auto_records = []
        for rec in vres.get("records", []):
            v = rec.get("verification") or {}
            auto_records.append(
                {
                    "hash": rec.get("program_hash"),
                    "full_score": v.get("full_score"),
                    "verified_score": v.get("verified_score"),
                    "delta": v.get("delta"),
                    "summary": rec.get("summary", ""),
                }
            )
        result["auto_verified"] = auto_records
        st_after = RunStore(out_dir)
        st_after.set_meta("last_result", result)
        st_after.close()
    return result
