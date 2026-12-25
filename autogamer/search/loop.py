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

from autogamer.eval.evaluate import EvalConfig, go_config, piece_config
from autogamer.eval.evaluate import full_config as make_full_config
from autogamer.eval.evaluate import proxy_config as make_proxy_config
from autogamer.rules import BUILTINS
from autogamer.rules.complexity import program_complexity
from autogamer.rules.program import canonical_program, program_hash
from autogamer.rules.program_ops import random_program
from autogamer.rules.search_mutate import (
    canonicalize_program_for_search,
    program_family,
    program_from_record,
    propose_program_mutation,
    propose_program_recombination,
)
from .archive import Archive, archive_key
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


@dataclass
class SearchConfig:
    budget_seconds: float = 300.0
    seed: int = 0
    proxy_config: EvalConfig = field(default_factory=make_proxy_config)
    full_config: EvalConfig = field(default_factory=make_full_config)
    promote_threshold: float = 0.5
    promote_batch: int = 5
    seed_full_top: int = 3
    restart_prob: float = 0.12
    builtins: list[str] | None = None
    max_candidates: int | None = None
    min_full_seconds: float = 6.0
    initial_full_estimate: float = 14.0
    parent_temperature: float = 0.12
    exploration_prob: float = 0.3
    # novelty-driven parent sampling and recombination
    novelty_prob: float = 0.10
    novelty_weight: float = 0.0
    crossover_prob: float = 0.05
    # Pareto-front parent sampling and focused single-op local refinement
    pareto_fraction: float = 0.2
    refine_prob: float = 0.15
    # adaptive operator weights updated from full-evaluation outcomes
    adapt_operators: bool = True
    operator_reward: float = 0.25
    operator_decay: float = 0.08
    max_complexity_score: int = 12
    workers: int = 1
    cache_path: str | None = None
    # optional calibrated profiles for special families reached by mutation;
    # None falls back to proxy_config/full_config (handy for tiny tests)
    go_proxy_config: EvalConfig | None = None
    go_full_config: EvalConfig | None = None
    piece_proxy_config: EvalConfig | None = None
    piece_full_config: EvalConfig | None = None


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
    archive = Archive(history=store.records(valid_only=True))
    for rec in store.records(fidelity="full", valid_only=True):
        known.add(record_key(rec))
        archive.add(rec)
    proxy_by_hash: dict[str, dict[str, Any]] = {}
    for rec in store.records(fidelity="proxy", valid_only=True):
        known.add(record_key(rec))
        proxy_by_hash[record_key(rec)] = rec
    bin_counts: dict[str, int] = {}
    counted_valid: set[str] = set()
    for rec in store.records(valid_only=True):
        rh = record_key(rec)
        if rh in counted_valid:
            continue
        counted_valid.add(rh)
        key = archive_key(rec)
        bin_counts[key] = bin_counts.get(key, 0) + 1
    full_durations: list[float] = []
    full_durations_by_family: dict[str, list[float]] = {}
    for rec in store.records(fidelity="full"):
        d = rec.get("duration_s")
        if d:
            dur = float(d)
            full_durations.append(dur)
            full_durations_by_family.setdefault(_record_family(rec), []).append(dur)

    rng = np.random.default_rng(cfg.seed + 1009 * store.count())
    t_start = time.time()
    deadline = t_start + max(0.0, cfg.budget_seconds)
    counters = {
        "proxy": 0,
        "full": 0,
        "promoted": 0,
        "cache_hits": 0,
        "novelty_parents": 0,
        "crossovers": 0,
    }
    model_dir = os.path.join(out_dir, "models")
    cache = EvalCache(cfg.cache_path) if cfg.cache_path else None
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else SyncExecutor()
    inflight: dict[Future, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    proposal_meta: dict[str, dict[str, Any]] = {}
    loaded_weights = store.get_meta("operator_weights", {}) or {}
    operator_weights: dict[str, float] = {
        str(k): float(v) for k, v in loaded_weights.items()
    }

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

    def family_config(family: str, fidelity: str) -> EvalConfig:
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

    def handle_result(task: dict[str, Any], raw: dict[str, Any], from_cache: bool) -> dict[str, Any]:
        rec = raw
        h = task["hash"]
        fidelity = task["fidelity"]
        eval_cfg = task["config"]
        fp = task["fingerprint"]
        fam = task.get("family", "classic")
        if from_cache:
            counters["cache_hits"] += 1
            rec["cache_hit"] = True
            rec["duration_s"] = 0.0
            if fidelity == "full" and cache is not None:
                cache.restore_models(fp, h, model_dir, eval_cfg.seeds)
            tag = "cached"
        else:
            tag = f"{rec.get('duration_s', 0.0)}s"
            if cache is not None:
                cache.put(fp, h, rec)
                if fidelity == "full":
                    cache.store_models(fp, h, model_dir, eval_cfg.seeds)
            if fidelity == "full":
                dur = float(rec.get("duration_s", 0.0))
                full_durations.append(dur)
                full_durations_by_family.setdefault(fam, []).append(dur)
        if not rec.get("program_hash"):
            rec["program_hash"] = h
        store.save_record(rec, parent_hash=task.get("parent_hash"), mutation=task.get("mutation"))
        known.add(h)
        if rec.get("valid"):
            archive.observe(rec)
        # Adaptive operator weights: reward operators behind successful full
        # evaluations, decay those behind failures/very weak candidates.
        if cfg.adapt_operators:
            mut = task.get("mutation") or {}
            ops = mut.get("ops") or []
            if ops:
                score_v = float(rec.get("score", 0.0))
                if fidelity == "full":
                    if rec.get("valid") and score_v >= cfg.promote_threshold:
                        for op in ops:
                            w = operator_weights.get(str(op), 1.0)
                            operator_weights[str(op)] = min(5.0, w * (1.0 + cfg.operator_reward))
                    elif not rec.get("valid") or score_v < cfg.promote_threshold - 0.15:
                        for op in ops:
                            w = operator_weights.get(str(op), 1.0)
                            operator_weights[str(op)] = max(0.1, w * (1.0 - cfg.operator_decay))
                elif fidelity == "proxy" and rec.get("valid") and score_v < 0.15:
                    for op in ops:
                        w = operator_weights.get(str(op), 1.0)
                        operator_weights[str(op)] = max(0.1, w * 0.995)
        if rec.get("valid") and h not in counted_valid:
            counted_valid.add(h)
            bkey = archive_key(rec)
            bin_counts[bkey] = bin_counts.get(bkey, 0) + 1
        if fidelity == "proxy":
            counters["proxy"] += 1
            if rec.get("valid"):
                proxy_by_hash[h] = rec
                pending.append(rec)
        else:
            counters["full"] += 1
            if rec.get("valid") and archive.add(rec):
                counters["promoted"] += 1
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
    ) -> tuple[Future, dict[str, Any]]:
        prog = canonical_program(program)
        h = precomputed_hash or program_hash(prog)
        known.add(h)
        family = program_family(prog)
        eval_cfg = family_config(family, fidelity)
        fp = config_fingerprint(eval_cfg)
        task = {
            "program": prog,
            "hash": h,
            "fidelity": fidelity,
            "family": family,
            "fingerprint": fp,
            "parent_hash": parent_hash,
            "mutation": mutation,
            "config": eval_cfg,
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
                "model_dir": model_dir if fidelity in ("full", "verified") else None,
            }
            fut = executor.submit(evaluate_worker, payload)
        if fidelity == "proxy" and (parent_hash is not None or mutation is not None):
            proposal_meta[h] = {"parent_hash": parent_hash, "mutation": mutation}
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

    def propose_candidate() -> tuple[dict[str, Any], str, str | None, dict[str, Any]] | None:
        for _ in range(25):
            archive_entries = archive.entries()
            entries = archive_entries if archive_entries else list(proxy_by_hash.values())
            do_restart = (not entries) or rng.random() < cfg.restart_prob
            parent_rec: dict[str, Any] | None = None
            local = False
            if not do_restart:
                local = rng.random() < cfg.refine_prob
                if local:
                    # Local refinement: pick from the Pareto front (or archive top)
                    # and apply a single focused operator.
                    front = archive.front_entries() if archive_entries else []
                    pool = front or entries
                    pool = sorted(
                        pool, key=lambda r: r.get("score", 0.0), reverse=True
                    )[: max(1, min(8, len(pool)))]
                    parent_rec = pool[int(rng.integers(len(pool)))]
                elif rng.random() < cfg.novelty_prob:
                    # Behavior-space novelty pick: favor parents far from what
                    # has already been evaluated.
                    weights = np.array(
                        [max(1e-6, archive.novelty(e)) for e in entries],
                        dtype=float,
                    )
                    probs = weights / weights.sum()
                    parent_rec = entries[int(rng.choice(len(entries), p=probs))]
                    counters["novelty_parents"] += 1
                elif rng.random() < cfg.exploration_prob:
                    # novelty-weighted pick across all archive bins (or the proxy pool
                    # before full incumbents exist): rarer behavioral bins are favoured.
                    weights = np.array(
                        [
                            1.0 / math.sqrt(1.0 + bin_counts.get(archive_key(e), 0))
                            for e in entries
                        ],
                        dtype=float,
                    )
                    probs = weights / weights.sum()
                    parent_rec = entries[int(rng.choice(len(entries), p=probs))]
                elif archive_entries and rng.random() < cfg.pareto_fraction:
                    # Pareto parent selection: draw from the non-dominated front
                    # so different criteria trade-offs keep contributing.
                    front = archive.front_entries() or archive_entries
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
                            + float(cfg.novelty_weight) * archive.novelty(e)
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
                ph: str | None = None
                mut: dict[str, Any] = {"type": "random"}
            else:
                parent_prog = program_from_record(parent_rec)
                if (
                    archive_entries
                    and len(archive_entries) > 1
                    and not local
                    and rng.random() < float(cfg.crossover_prob)
                ):
                    parent_family = program_family(parent_prog)
                    mates = [
                        e
                        for e in archive_entries
                        if record_key(e) != record_key(parent_rec)
                        and program_family(program_from_record(e)) == parent_family
                    ]
                    if mates:
                        mate = mates[int(rng.integers(len(mates)))]
                        crossed = propose_program_recombination(
                            parent_prog,
                            program_from_record(mate),
                            rng,
                            max_complexity_score=cfg.max_complexity_score,
                        )
                        if crossed is not None:
                            ch = program_hash(crossed)
                            if ch not in known:
                                counters["crossovers"] += 1
                                return (
                                    crossed,
                                    ch,
                                    record_key(parent_rec),
                                    {
                                        "type": "crossover",
                                        "ops": ["crossover"],
                                        "parent2_hash": record_key(mate),
                                    },
                                )
                res = propose_program_mutation(
                    parent_prog,
                    rng,
                    operator_weights=operator_weights if cfg.adapt_operators else None,
                    n_ops=1 if local else None,
                    max_complexity_score=cfg.max_complexity_score,
                )
                if res is None:
                    continue
                cand_prog, ops_used = res
                ph = record_key(parent_rec)
                mut = {
                    "type": "refine" if local else "mutate",
                    "ops": ops_used,
                    "changed": _diff_programs(parent_prog, cand_prog),
                }
            h = program_hash(cand_prog)
            if h in known:
                continue
            return cand_prog, h, ph, mut
        return None

    try:
        # ---- seed with builtins -----------------------------------------
        builtin_names = (
            cfg.builtins
            if cfg.builtins is not None
            else default_builtin_names()
        )
        seed_records: list[dict[str, Any]] = []
        seed_futures: list[Future] = []
        for name in builtin_names:
            if remaining() <= 0 and (seed_records or seed_futures):
                break
            prog = builtin_program(BUILTINS[name])
            h = program_hash(prog)
            if store.has(h, "proxy"):
                rec = store.record_for(h, "proxy")
                if rec is not None:
                    seed_records.append(rec)
                continue
            fut, _task = submit(prog, "proxy", mutation={"type": "seed"})
            seed_futures.append(fut)
        if seed_futures:
            wait(seed_futures, return_when=ALL_COMPLETED)
            for fut in seed_futures:
                if fut in inflight:
                    seed_records.append(process_future(fut))

        valid_seeds = sorted(
            [
                r
                for r in seed_records
                if r.get("valid") and r.get("fidelity") == "proxy"
            ],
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
                    archive.add(cached_full)
                continue
            submit(program_from_record(rec), "full", precomputed_hash=h, mutation={"type": "seed"})
        if inflight:
            wait(list(inflight.keys()), return_when=ALL_COMPLETED)
            for fut in list(inflight.keys()):
                process_future(fut)

        # ---- evolution loop ---------------------------------------------
        started = 0
        while True:
            if remaining() <= 0 and not inflight:
                break
            if cfg.max_candidates is not None and started >= cfg.max_candidates and not inflight:
                break

            # promote the best pending proxy batch whenever a worker slot is free
            if pending and len(inflight) < workers:
                best = max(pending, key=lambda r: r.get("score", 0.0))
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
                            )

            # fill free worker slots with fresh proxy candidates
            while (
                remaining() > 0
                and len(inflight) < workers
                and (cfg.max_candidates is None or started < cfg.max_candidates)
            ):
                proposal = propose_candidate()
                if proposal is None:
                    break
                cand_prog, h, ph, mut = proposal
                started += 1
                submit(cand_prog, "proxy", ph, mut, precomputed_hash=h)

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
    if cfg.adapt_operators:
        store.set_meta("operator_weights", operator_weights)
    full_records = store.records(fidelity="full", valid_only=True)
    best_rec: dict[str, Any] | None = None
    if full_records:
        best_rec = max(full_records, key=lambda r: r.get("score", 0.0))
    result = {
        "run_dir": out_dir,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "new_evaluations": counters,
        "total_proxy": store.count("proxy"),
        "total_full": store.count("full"),
        "archive_bins": len(archive),
        "pareto_front": len(archive.front_entries()),
        "novelty_parents": int(counters.get("novelty_parents", 0)),
        "crossovers": int(counters.get("crossovers", 0)),
        "operator_weights": (
            {k: round(v, 3) for k, v in sorted(operator_weights.items())}
            if cfg.adapt_operators
            else {}
        ),
        "best": (
            {
                "hash": best_rec["program_hash"],
                "score": best_rec["score"],
                "summary": best_rec["summary"],
            }
            if best_rec
            else None
        ),
    }
    store.close()
    return result
