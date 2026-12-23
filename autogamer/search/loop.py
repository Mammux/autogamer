"""Time-budgeted evolution loop with cheap proxy evaluation and full promotion."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from autogamer.eval.evaluate import EvalConfig, evaluate_ruleset
from autogamer.eval.evaluate import full_config as make_full_config
from autogamer.eval.evaluate import proxy_config as make_proxy_config
from autogamer.rules import (
    BUILTINS,
    Ruleset,
    canonical_ruleset,
    propose_mutation,
    random_ruleset,
    ruleset_from_dict,
    ruleset_hash,
    ruleset_to_dict,
)
from autogamer.rules.schema import summary
from .archive import Archive
from .store import RunStore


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


def _diff_rulesets(parent: Ruleset, child: Ruleset) -> dict[str, Any]:
    a = ruleset_to_dict(parent)
    b = ruleset_to_dict(child)
    out: dict[str, Any] = {}
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            va, vb = a.get(k), b.get(k)
            out[k] = [list(va) if isinstance(va, tuple) else va, list(vb) if isinstance(vb, tuple) else vb]
    return out


def _error_record(rs: Ruleset, cfg: EvalConfig, exc: Exception) -> dict[str, Any]:
    return {
        "ruleset_hash": ruleset_hash(rs),
        "ruleset": ruleset_to_dict(rs),
        "summary": summary(rs),
        "valid": False,
        "errors": [f"evaluation error: {type(exc).__name__}: {exc}"],
        "fidelity": cfg.fidelity,
        "score": 0.0,
        "interesting": False,
        "criteria": {},
        "descriptors": {},
        "training": {},
        "sample_games": [],
        "config": cfg.to_dict(),
    }


def run_search(
    out_dir: str,
    cfg: SearchConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    cfg = cfg or SearchConfig()
    store = RunStore(out_dir)
    store.set_meta("search_config", asdict(cfg))
    store.set_meta("last_started_at", time.time())
    known = store.known_hashes()
    archive = Archive()
    for rec in store.records(fidelity="full", valid_only=True):
        archive.add(rec)
    proxy_by_hash: dict[str, dict[str, Any]] = {
        r["ruleset_hash"]: r for r in store.records(fidelity="proxy", valid_only=True)
    }
    full_durations: list[float] = []
    for rec in store.records(fidelity="full"):
        d = rec.get("duration_s")
        if d:
            full_durations.append(float(d))

    rng = np.random.default_rng(cfg.seed + 1009 * store.count())
    t_start = time.time()
    deadline = t_start + max(0.0, cfg.budget_seconds)
    counters = {"proxy": 0, "full": 0, "promoted": 0}
    model_dir = os.path.join(out_dir, "models")

    def remaining() -> float:
        return deadline - time.time()

    def est_full() -> float:
        if full_durations:
            return max(cfg.min_full_seconds, float(np.mean(full_durations[-5:])))
        return cfg.initial_full_estimate

    def log(msg: str) -> None:
        if progress is not None:
            progress(msg)

    def run_eval(
        rs: Ruleset,
        fidelity: str,
        parent_hash: str | None = None,
        mutation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        h = ruleset_hash(rs)
        if store.has(h, fidelity):
            cached = store.record_for(h, fidelity)
            return cached
        eval_cfg = cfg.full_config if fidelity == "full" else cfg.proxy_config
        t0 = time.time()
        try:
            rec = evaluate_ruleset(
                rs,
                eval_cfg,
                save_games=(fidelity == "full"),
                model_dir=model_dir if fidelity == "full" else None,
            )
        except Exception as exc:  # keep the run alive if one candidate breaks
            rec = _error_record(rs, eval_cfg, exc)
        rec["duration_s"] = round(time.time() - t0, 2)
        store.save_record(rec, parent_hash=parent_hash, mutation=mutation)
        known.add(h)
        if fidelity == "full":
            full_durations.append(float(rec["duration_s"]))
            counters["full"] += 1
        else:
            counters["proxy"] += 1
        if rec.get("valid"):
            if fidelity == "proxy":
                proxy_by_hash[h] = rec
        log(
            f"{fidelity:5s} {h} score={rec.get('score', 0.0):.3f} "
            f"valid={rec.get('valid')} {rec.get('summary', '')} ({rec['duration_s']}s, "
            f"left {max(0.0, remaining()):.0f}s)"
        )
        return rec

    # ---- seed with builtins ---------------------------------------------
    builtin_names = cfg.builtins if cfg.builtins is not None else list(BUILTINS)
    seed_records: list[dict[str, Any]] = []
    for name in builtin_names:
        if remaining() <= 0 and seed_records:
            break
        rs = BUILTINS[name]
        rec = run_eval(rs, "proxy")
        seed_records.append(rec)
    valid_seeds = sorted(
        [r for r in seed_records if r.get("valid") and r.get("fidelity") == "proxy"],
        key=lambda r: r.get("score", 0.0),
        reverse=True,
    )
    for rec in valid_seeds[: cfg.seed_full_top]:
        if remaining() < est_full() * 0.7:
            break
        rs = ruleset_from_dict(rec["ruleset"])
        full = run_eval(rs, "full")
        if full.get("valid"):
            if archive.add(full):
                counters["promoted"] += 1

    # ---- evolution loop -------------------------------------------------
    pending: list[dict[str, Any]] = []
    while remaining() > 0 and (
        cfg.max_candidates is None or counters["proxy"] < cfg.max_candidates
    ):
        # propose an unseen, structurally valid candidate
        candidate: Ruleset | None = None
        parent_hash: str | None = None
        mutation: dict[str, Any] | None = None
        for _ in range(25):
            entries = archive.entries()
            if not entries:
                entries = sorted(
                    proxy_by_hash.values(), key=lambda r: r.get("score", 0.0), reverse=True
                )[:20]
            do_restart = (not entries) or rng.random() < cfg.restart_prob
            parent_rec: dict[str, Any] | None = None
            if not do_restart:
                scores = np.array([e.get("score", 0.0) for e in entries], dtype=float)
                z = (scores - scores.max()) / max(1e-6, cfg.parent_temperature)
                probs = np.exp(z)
                probs /= probs.sum()
                parent_rec = entries[int(rng.choice(len(entries), p=probs))]
            if parent_rec is None:
                cand = random_ruleset(rng)
                ph = None
                mut: dict[str, Any] = {"type": "random"}
            else:
                parent_rs = ruleset_from_dict(parent_rec["ruleset"])
                cand = propose_mutation(parent_rs, rng)
                if cand is None:
                    continue
                ph = parent_rec["ruleset_hash"]
                mut = {"type": "mutate", "changed": _diff_rulesets(parent_rs, cand)}
            cand = canonical_ruleset(cand)
            if ruleset_hash(cand) in known:
                continue
            candidate, parent_hash, mutation = cand, ph, mut
            break
        if candidate is None:
            continue

        rec = run_eval(candidate, "proxy", parent_hash=parent_hash, mutation=mutation)
        if rec.get("valid"):
            pending.append(rec)

        if pending:
            best = max(pending, key=lambda r: r.get("score", 0.0))
            ready = best.get("score", 0.0) >= cfg.promote_threshold or len(pending) >= cfg.promote_batch
            if ready and remaining() >= est_full() * 0.7:
                rs = ruleset_from_dict(best["ruleset"])
                full = run_eval(rs, "full")
                if full.get("valid") and archive.add(full):
                    counters["promoted"] += 1
                pending.clear()

    store.set_meta("last_finished_at", time.time())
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
        "best": (
            {
                "hash": best_rec["ruleset_hash"],
                "score": best_rec["score"],
                "summary": best_rec["summary"],
            }
            if best_rec
            else None
        ),
    }
    store.close()
    return result
