"""Post-hoc audit of a search run: funnel, quality, coverage, operators, lineage."""

from __future__ import annotations

import json
import math
import os
import statistics
from collections import Counter, defaultdict
from typing import Any

from autogamer.eval.calibration import (
    DEFAULT_INTERESTING_THRESHOLD,
    DEFAULT_VERIFIED_GOOD_THRESHOLD,
)
from autogamer.search.archive import archive_key
from autogamer.search.coverage import coverage_summary, record_features
from autogamer.search.store import RunStore

_FIDELITIES = ("proxy", "full", "verified")
_CRITERIA = ("depth", "skill", "balance", "decisiveness", "tension", "diversity", "planning")


def _score_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(float(statistics.mean(values)), 4),
        "median": round(float(statistics.median(values)), 4),
        "min": round(float(min(values)), 4),
        "max": round(float(max(values)), 4),
    }


def _operator_bandit_summary(
    operator_stats: dict[str, Any],
    prior: float,
) -> dict[str, Any]:
    """Derive rates and Beta posterior uncertainty from tracked operator stats."""
    p = max(1e-6, float(prior))
    out: dict[str, Any] = {}
    for op, raw in sorted((operator_stats or {}).items()):
        if not isinstance(raw, dict):
            continue
        attempts = int(raw.get("attempts", 0) or 0)
        valid = int(raw.get("valid", 0) or 0)
        full = int(raw.get("full", 0) or 0)
        full_valid = int(raw.get("full_valid", 0) or 0)
        full_good = int(raw.get("full_good", 0) or 0)
        confirmed = int(raw.get("confirmed", 0) or 0)
        confirmed_valid = int(raw.get("confirmed_valid", 0) or 0)
        confirmed_good = int(raw.get("confirmed_good", 0) or 0)
        successes = float(raw.get("successes", 0.0) or 0.0)
        failures = float(raw.get("failures", 0.0) or 0.0)
        alpha = p + successes
        beta = p + failures
        total = max(1e-9, alpha + beta)
        mean = alpha / total
        variance = alpha * beta / (total * total * (total + 1.0))
        out[str(op)] = {
            "attempts": attempts,
            "valid": valid,
            "valid_rate": round(valid / attempts, 4) if attempts else None,
            "full": full,
            "full_valid": full_valid,
            "full_good": full_good,
            "full_yield": round(full_valid / attempts, 4) if attempts else None,
            "full_good_rate": round(full_good / full, 4) if full else None,
            "full_score_mean": (
                round(float(raw.get("full_score_sum", 0.0)) / full_valid, 4)
                if full_valid
                else None
            ),
            "confirmed": confirmed,
            "confirmed_valid": confirmed_valid,
            "confirmed_good": confirmed_good,
            "confirmed_yield": (
                round(confirmed_valid / attempts, 4) if attempts else None
            ),
            "confirmed_good_rate": (
                round(confirmed_good / confirmed, 4) if confirmed else None
            ),
            "confirmed_score_mean": (
                round(float(raw.get("confirmed_score_sum", 0.0)) / confirmed_valid, 4)
                if confirmed_valid
                else None
            ),
            "successes": round(successes, 4),
            "failures": round(failures, 4),
            "posterior_mean": round(mean, 4),
            "uncertainty": round(math.sqrt(max(0.0, variance)), 4),
        }
    return out


def _op_names_from_mutation(mut: dict[str, Any]) -> list[str]:
    ops = mut.get("ops")
    if isinstance(ops, list) and ops:
        return [str(op) for op in ops]
    if mut.get("operator"):
        return [str(mut["operator"])]
    return [str(mut.get("type", "unknown"))]


def _lineage_depth(h: str, parents: dict[str, str | None], cache: dict[str, int]) -> int:
    if h in cache:
        return cache[h]
    p = parents.get(h)
    if not p or p not in parents or p == h:
        cache[h] = 0
        return 0
    if p in cache:
        cache[h] = cache[p] + 1
        return cache[h]
    # guard against cycles while walking
    seen: set[str] = {h}
    chain = 0
    cur = p
    while cur and cur in parents and cur not in seen:
        seen.add(cur)
        chain += 1
        cur = parents.get(cur)
    cache[h] = chain
    return chain


def audit_run(run_dir: str) -> dict[str, Any]:
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    store = RunStore(run_dir)
    try:
        records = store.records()
        search_config = store.get_meta("search_config") or {}
        last_result = store.get_meta("last_result") or {}
        operator_weights = store.get_meta("operator_weights") or {}
        operator_stats = store.get_meta("operator_stats") or {}
        migrations = store.get_meta("island_migrations") or []
        started = store.get_meta("last_started_at")
        finished = store.get_meta("last_finished_at")
        lineage_rows = store.conn.execute(
            "SELECT child_hash, parent_hash, mutation FROM lineage"
        ).fetchall()
        eval_span = store.conn.execute(
            "SELECT MIN(created_at), MAX(created_at) FROM evaluations"
        ).fetchone()
        total_rows = int(
            store.conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0]
        )
    finally:
        store.close()

    # ---- funnel / validity ------------------------------------------------
    by_fidelity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        fid = str(rec.get("fidelity", "full"))
        by_fidelity[fid].append(rec)
        by_hash[str(rec.get("program_hash") or "")].append(rec)

    funnel: dict[str, Any] = {}
    invalid_reasons: Counter[str] = Counter()
    for fid in _FIDELITIES:
        recs = by_fidelity.get(fid, [])
        valid = [r for r in recs if r.get("valid")]
        invalid = [r for r in recs if not r.get("valid")]
        funnel[fid] = {
            "total": len(recs),
            "valid": len(valid),
            "invalid": len(invalid),
            "valid_rate": round(len(valid) / len(recs), 4) if recs else None,
        }
        for r in invalid:
            for err in (r.get("errors") or ["invalid"])[:2]:
                msg = str(err)
                if msg.startswith("evaluation error:"):
                    msg = msg[:120]
                invalid_reasons[msg] += 1
    funnel["evaluation_rows"] = total_rows

    # ---- quality ----------------------------------------------------------
    valid_hashes = {h for h, recs in by_hash.items() if any(r.get("valid") for r in recs)}
    full_valid = [r for r in by_fidelity.get("full", []) if r.get("valid")]
    proxy_valid = [r for r in by_fidelity.get("proxy", []) if r.get("valid")]
    full_unique = {}
    for r in full_valid:
        full_unique[str(r.get("program_hash"))] = r
    full_valid = list(full_unique.values())
    verified_valid = [r for r in by_fidelity.get("verified", []) if r.get("valid")]
    verified_by_hash = {
        str(r.get("program_hash") or ""): r for r in verified_valid
    }

    def effective_score(rec: dict[str, Any]) -> float | None:
        h = str(rec.get("program_hash") or "")
        vrec = verified_by_hash.get(h)
        if vrec is not None:
            return float(vrec.get("score", 0.0))
        status = str((rec.get("confirmation") or {}).get("status", ""))
        if status in ("pending", "failed", "unconfirmed"):
            return None
        return float(rec.get("score", 0.0))

    full_scores = [float(r.get("score", 0.0)) for r in full_valid]
    effective_scores = [
        s for s in (effective_score(r) for r in full_valid) if s is not None
    ]
    def record_threshold(r: dict[str, Any]) -> float:
        cal = r.get("calibration") or {}
        if cal.get("interesting_threshold") is not None:
            return float(cal["interesting_threshold"])
        cfg = r.get("config") or {}
        if cfg.get("interesting_threshold") is not None:
            return float(cfg["interesting_threshold"])
        return float(DEFAULT_INTERESTING_THRESHOLD)

    interesting = [
        r
        for r in full_valid
        if r.get("interesting")
        or float(r.get("score", 0.0)) >= record_threshold(r)
    ]
    confirm_status = Counter(
        str((r.get("confirmation") or {}).get("status", "none"))
        for r in full_valid
    )
    confirm_pairs = []
    for r in full_valid:
        vrec = verified_by_hash.get(str(r.get("program_hash") or ""))
        if vrec is not None:
            confirm_pairs.append(
                (float(r.get("score", 0.0)), float(vrec.get("score", 0.0)))
            )
    confirm_deltas = [v - f for f, v in confirm_pairs]
    verified_good_pairs: list[tuple[dict[str, Any], float, float]] = []
    for r in full_valid:
        vrec = verified_by_hash.get(str(r.get("program_hash") or ""))
        if vrec is not None:
            ver_s = float(vrec.get("score", 0.0))
            if ver_s >= DEFAULT_VERIFIED_GOOD_THRESHOLD:
                verified_good_pairs.append(
                    (r, float(r.get("score", 0.0)), ver_s)
                )
    flagged_good = sum(
        1
        for r, full_s, _ver_s in verified_good_pairs
        if r.get("interesting") or full_s >= record_threshold(r)
    )
    confirmation = {
        "status_counts": dict(sorted(confirm_status.items())),
        "verified_pairs": len(confirm_pairs),
        "delta_mean": (
            round(statistics.mean(confirm_deltas), 4) if confirm_deltas else None
        ),
        "delta_min": round(min(confirm_deltas), 4) if confirm_deltas else None,
        "delta_max": round(max(confirm_deltas), 4) if confirm_deltas else None,
        "verified_good_threshold": DEFAULT_VERIFIED_GOOD_THRESHOLD,
        "verified_good_count": len(verified_good_pairs),
        "verified_good_flagged": flagged_good,
        "verified_good_recall": (
            round(flagged_good / len(verified_good_pairs), 4)
            if verified_good_pairs
            else None
        ),
    }
    criteria_means: dict[str, float | None] = {}
    for name in _CRITERIA:
        vals: list[float] = []
        for r in full_valid:
            entry = (r.get("criteria") or {}).get(name)
            if isinstance(entry, dict) and entry.get("score") is not None:
                vals.append(float(entry["score"]))
        criteria_means[name] = round(statistics.mean(vals), 4) if vals else None
    multipliers = [
        float(r.get("utilization_multiplier", 1.0))
        for r in full_valid
        if r.get("utilization_multiplier") is not None
    ]
    ranked_full = [
        (r, effective_score(r)) for r in full_valid if effective_score(r) is not None
    ]
    ranked_full.sort(key=lambda item: float(item[1] or 0.0), reverse=True)
    top = [r for r, _s in ranked_full[:5]]
    proxy_full_pairs: list[tuple[float, float]] = []
    for recs in by_hash.values():
        pr = [r for r in recs if r.get("fidelity") == "proxy" and r.get("valid")]
        fr = [r for r in recs if r.get("fidelity") == "full" and r.get("valid")]
        if pr and fr:
            eff = effective_score(fr[-1])
            if eff is not None:
                proxy_full_pairs.append(
                    (float(pr[-1].get("score", 0.0)), float(eff))
                )
    proxy_full_corr: float | None = None
    if len(proxy_full_pairs) >= 3:
        xs = [p[0] for p in proxy_full_pairs]
        ys = [p[1] for p in proxy_full_pairs]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        if vx > 1e-12 and vy > 1e-12:
            proxy_full_corr = round(
                sum((x - mx) * (y - my) for x, y in proxy_full_pairs)
                / math.sqrt(vx * vy),
                4,
            )
    quality = {
        "proxy_full_correlation": proxy_full_corr,
        "proxy_full_pairs": len(proxy_full_pairs),
        "pipeline_valid_programs": len(valid_hashes),
        "full_valid": len(full_valid),
        "proxy_valid": len(proxy_valid),
        "full_scores": _score_stats(full_scores),
        "confirmed_scores": _score_stats(effective_scores),
        "full_point_scores": _score_stats(
            [float(r.get("score_point", r.get("score", 0.0))) for r in full_valid]
        ),
        "proxy_scores": _score_stats([float(r.get("score", 0.0)) for r in proxy_valid]),
        "interesting_count": len(interesting),
        "interesting_rate": round(len(interesting) / len(full_valid), 4) if full_valid else None,
        "criteria_means": criteria_means,
        "utilization_multiplier_mean": (
            round(statistics.mean(multipliers), 4) if multipliers else None
        ),
        "penalized_full_count": sum(1 for m in multipliers if m < 0.999),
        "solver_solved_count": sum(
            1 for r in full_valid if ((r.get("descriptors") or {}).get("solver") or {}).get("solved")
        ),
        "search_verified_count": sum(
            1 for r in full_valid if (r.get("descriptors") or {}).get("search_verification")
        ),
        "top": [
            {
                "hash": r.get("program_hash"),
                "score": round(float(effective_score(r) or 0.0), 4),
                "full_score": round(float(r.get("score", 0.0)), 4),
                "summary": r.get("summary", ""),
            }
            for r in top
        ],
    }

    # ---- coverage / diversity --------------------------------------------
    coverage = coverage_summary(records)
    family_counts: Counter[str] = Counter()
    topology_counts: Counter[str] = Counter()
    feature_programs: dict[str, int] = defaultdict(int)
    seen_hashes: set[str] = set()
    for rec in records:
        if not rec.get("valid"):
            continue
        h = str(rec.get("program_hash") or "")
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        topology_counts[
            str(
                ((rec.get("program") or {}).get("board") or {}).get(
                    "topology", "square"
                )
                or "square"
            )
        ] += 1
        for feat in record_features(rec):
            feature_programs[feat] += 1
            if feat.startswith("family:"):
                family_counts[feat.split(":", 1)[1]] += 1
    bin_count = 0
    try:
        bin_count = len(
            {
                archive_key(r)
                for r in (full_valid or proxy_valid)
            }
        )
    except Exception:
        bin_count = 0
    top10_full = [
        r for r, _s in sorted(
            (
                (r, effective_score(r))
                for r in full_valid
                if effective_score(r) is not None
            ),
            key=lambda item: float(item[1] or 0.0),
            reverse=True,
        )
    ][:10]
    try:
        top10_bins = [archive_key(r) for r in top10_full]
        top10_dup = len(top10_bins) - len(set(top10_bins))
    except Exception:
        top10_dup = 0
    diversity = {
        "unique_valid_programs": len(valid_hashes),
        "families": dict(sorted(family_counts.items())),
        "topologies": dict(sorted(topology_counts.items())),
        "top10_duplicate_bins": top10_dup,
        "distinct_features": coverage["distinct_features"],
        "archive_bins_observed": bin_count,
        "feature_program_counts": dict(sorted(feature_programs.items())),
    }

    # ---- lineage / operators ---------------------------------------------
    parents: dict[str, str | None] = {}
    mutations: dict[str, dict[str, Any]] = {}
    island_records: Counter[str] = Counter()
    for row in lineage_rows:
        child = str(row["child_hash"])
        parents[child] = row["parent_hash"]
        try:
            mut = json.loads(row["mutation"]) if row["mutation"] else {}
        except Exception:
            mut = {}
        mutations[child] = mut
        island_val = mut.get("island")
        if island_val is not None:
            island_records[str(island_val)] += 1
    depth_cache: dict[str, int] = {}
    depths = {h: _lineage_depth(h, parents, depth_cache) for h in valid_hashes if h in parents}
    lineage_summary = {
        "lineage_rows": len(lineage_rows),
        "programs_with_parent": sum(1 for h in valid_hashes if parents.get(h)),
        "mean_depth": round(statistics.mean(depths.values()), 3) if depths else 0.0,
        "max_depth": max(depths.values()) if depths else 0,
        "island_record_counts": dict(sorted(island_records.items())),
        "migrations_events": len(migrations),
        "migrations_moved": sum(int(m.get("moved", 0)) for m in migrations if isinstance(m, dict)),
    }

    op_stats: dict[str, dict[str, Any]] = {}

    def ensure_op(name: str) -> dict[str, Any]:
        return op_stats.setdefault(
            name,
            {
                "attempts": 0,
                "valid": 0,
                "proxy": 0,
                "full": 0,
                "full_valid": 0,
                "full_scores": [],
            },
        )

    for child, mut in mutations.items():
        recs = by_hash.get(child, [])
        names = _op_names_from_mutation(mut)
        for op in names:
            st = ensure_op(op)
            st["attempts"] += 1
            st["valid"] += 1 if any(r.get("valid") for r in recs) else 0
            fid_set = {r.get("fidelity") for r in recs}
            st["proxy"] += 1 if "proxy" in fid_set else 0
            st["full"] += 1 if "full" in fid_set else 0
            if "full" in fid_set:
                full_recs = [r for r in recs if r.get("fidelity") == "full" and r.get("valid")]
                if full_recs:
                    st["full_valid"] += 1
                    effs = [
                        s for s in (effective_score(r) for r in full_recs)
                        if s is not None
                    ]
                    if effs:
                        st["full_scores"].append(max(effs))
    operators: dict[str, Any] = {}
    for op, st in sorted(op_stats.items(), key=lambda kv: (-kv[1]["attempts"], kv[0])):
        scores = st.pop("full_scores")
        st["full_score_mean"] = round(statistics.mean(scores), 4) if scores else None
        st["full_score_max"] = round(max(scores), 4) if scores else None
        st["valid_rate"] = round(st["valid"] / st["attempts"], 4) if st["attempts"] else None
        st["full_yield"] = round(st["full_valid"] / st["attempts"], 4) if st["attempts"] else None
        operators[op] = st
    attempt_counts = [st["attempts"] for st in operators.values() if st["attempts"] > 0]
    op_entropy: float | None = None
    if len(attempt_counts) > 1:
        total_attempts = sum(attempt_counts)
        ent = -sum(
            (n / total_attempts) * math.log(n / total_attempts) for n in attempt_counts
        )
        op_entropy = round(ent / math.log(len(attempt_counts)), 4)
    weight_values = [float(v) for v in (operator_weights or {}).values()]
    default_allocation = "bandit" if operator_stats else "multiplicative"
    allocation = str(search_config.get("operator_allocation", default_allocation))
    if operator_stats and "operator_allocation" not in search_config:
        allocation = "bandit"
    cap = float(search_config.get("operator_weight_cap", 5.0))
    floor = float(search_config.get("operator_weight_floor", 0.1))
    prior = float(search_config.get("operator_bandit_prior", 1.0))
    bandit_stats = _operator_bandit_summary(operator_stats, prior)
    weight_stats = None
    if weight_values:
        weight_stats = {
            "allocation": allocation,
            "count": len(weight_values),
            "mean": round(statistics.mean(weight_values), 3),
            "min": round(min(weight_values), 3),
            "max": round(max(weight_values), 3),
        }
        if allocation != "bandit":
            weight_stats.update(
                {
                    "at_cap": sum(1 for v in weight_values if v >= cap - 1e-6),
                    "at_floor": sum(1 for v in weight_values if v <= floor + 1e-6),
                    "cap": cap,
                    "floor": floor,
                }
            )

    wall = None
    if started and finished and finished >= started:
        wall = round(float(finished) - float(started), 2)
    elif eval_span and eval_span[0] is not None and eval_span[1] is not None:
        wall = round(float(eval_span[1]) - float(eval_span[0]), 2)
    result_info = {
        "run_dir": run_dir,
        "config": search_config,
        "search_elapsed_seconds": last_result.get("elapsed_seconds"),
        "wall_seconds_last_session": wall,
        "new_evaluations": last_result.get("new_evaluations", {}),
        "archive_bins_reported": last_result.get("archive_bins"),
        "pareto_front_reported": last_result.get("pareto_front"),
        "coverage_reported": last_result.get("coverage"),
        "auto_verified": last_result.get("auto_verified", []),
        "operator_allocation": allocation,
        "operator_weights": operator_weights,
        "operator_weight_stats": weight_stats,
        "operator_bandit_stats": bandit_stats,
        "operator_bandit_prior": prior,
        "operator_attempt_entropy": op_entropy,
    }
    return {
        "run_dir": run_dir,
        "run": result_info,
        "funnel": funnel,
        "quality": quality,
        "confirmation": confirmation,
        "coverage": coverage,
        "diversity": diversity,
        "lineage": lineage_summary,
        "operators": operators,
        "invalid_reasons": dict(invalid_reasons.most_common(15)),
    }


def format_audit(report: dict[str, Any]) -> str:
    run = report["run"]
    cfg = run.get("config") or {}
    lines: list[str] = []
    lines.append(f"Audit: {report['run_dir']}")
    if cfg:
        keep = (
            "budget_seconds", "seed", "workers", "islands", "novelty_prob",
            "novelty_weight", "coverage_prob", "crossover_prob",
            "module_mutation_prob", "module_crossover_prob", "adapt_operators",
            "operator_allocation", "operator_bandit_prior",
            "operator_confirm_weight", "operator_invalid_weight",
            "uniform_explore_prob", "operator_weight_cap", "operator_weight_floor",
            "frontier_operator_boost",
            "max_special_share", "promote_batch", "cohort_promotion",
            "bin_novelty_bonus", "top_duplicate_penalty",
            "target_non_square_share", "topology_explore_boost",
            "verify_special_top", "verify_top", "frontier_builtins",
            "confirm_in_loop", "confirm_threshold", "confirm_archive_top",
            "max_candidates", "builtins",
        )
        bits = [f"{k}={cfg.get(k)}" for k in keep if cfg.get(k) is not None]
        lines.append("Config: " + " ".join(bits))
    elapsed = run.get("search_elapsed_seconds")
    if elapsed is None:
        elapsed = run.get("wall_seconds_last_session")
    if elapsed is not None:
        lines.append(f"Elapsed: {float(elapsed):.1f}s")
    new_ev = run.get("new_evaluations") or {}
    if new_ev:
        lines.append(
            "Last session: " + " ".join(f"{k}={v}" for k, v in sorted(new_ev.items()))
        )

    funnel = report["funnel"]
    bits = []
    for fid in _FIDELITIES:
        f = funnel.get(fid) or {}
        bits.append(
            f"{fid}={f.get('total', 0)} (valid {f.get('valid', 0)}, invalid {f.get('invalid', 0)})"
        )
    lines.append("Funnel: " + "; ".join(bits))

    q = report["quality"]
    fs = q["full_scores"]
    if fs["count"]:
        lines.append(
            f"Full quality: n={fs['count']} mean={fs['mean']:.3f} median={fs['median']:.3f} "
            f"max={fs['max']:.3f}; interesting={q['interesting_count']} "
            f"({(q['interesting_rate'] or 0) * 100:.1f}%)"
        )
    else:
        lines.append("Full quality: no valid full evaluations")
    fps = q.get("full_point_scores") or {}
    if fps.get("count") and abs((fps.get("mean") or 0.0) - (fs.get("mean") or 0.0)) > 1e-6:
        lines.append(
            f"Full point-score mean={fps['mean']:.3f} max={fps['max']:.3f} "
            f"(LCB score mean={fs['mean']:.3f} max={fs['max']:.3f})"
        )
    cs = q.get("confirmed_scores") or {}
    if cs.get("count"):
        lines.append(
            f"Confirmed quality: n={cs['count']} mean={cs['mean']:.3f} "
            f"median={cs['median']:.3f} max={cs['max']:.3f}"
        )
    conf = report.get("confirmation") or {}
    if conf.get("status_counts"):
        status_txt = " ".join(
            f"{k}={v}" for k, v in sorted(conf["status_counts"].items())
        )
        delta_txt = ""
        if conf.get("verified_pairs"):
            delta_txt = (
                f"; verified pairs={conf['verified_pairs']} "
                f"delta_mean={conf.get('delta_mean', 0.0):+.3f} "
                f"range=[{conf.get('delta_min', 0.0):+.3f},{conf.get('delta_max', 0.0):+.3f}]"
            )
        if conf.get("verified_good_count"):
            delta_txt += (
                f"; verified_good[>={conf.get('verified_good_threshold', 0.55):.2f}] "
                f"flagged={conf.get('verified_good_flagged', 0)}/"
                f"{conf.get('verified_good_count', 0)} "
                f"(recall={conf.get('verified_good_recall', 0.0):.2f})"
            )
        lines.append(f"Confirmation: {status_txt}{delta_txt}")
    ps = q["proxy_scores"]
    if ps["count"]:
        lines.append(
            f"Proxy quality: n={ps['count']} mean={ps['mean']:.3f} max={ps['max']:.3f}"
        )
    if q.get("proxy_full_correlation") is not None:
        lines.append(
            f"Proxy/full score correlation: {q['proxy_full_correlation']:.3f} "
            f"(n={q.get('proxy_full_pairs', 0)} pairs)"
        )
    cm = q.get("criteria_means") or {}
    crit_bits = [f"{k}={v:.2f}" for k, v in cm.items() if v is not None]
    if crit_bits:
        lines.append("Criteria means: " + " ".join(crit_bits))
    if q.get("top"):
        lines.append("Top full:")
        for row in q["top"]:
            full_s = row.get("full_score")
            extra = (
                f" (full {full_s:.3f})"
                if full_s is not None and abs(float(full_s) - float(row["score"])) > 1e-4
                else ""
            )
            lines.append(
                f"  {row['score']:.3f}{extra}  {row['summary']}  [{row['hash']}]"
            )

    cov = report["coverage"]
    lines.append(
        f"Coverage: core={len(cov.get('core_found', []))}/{len(cov.get('core_found', [])) + len(cov.get('core_missing', []))} "
        f"({cov.get('core_coverage', 0.0) * 100:.1f}%) "
        f"programs={cov.get('programs', 0)} distinct_features={cov.get('distinct_features', 0)}"
    )
    if cov.get("core_missing"):
        lines.append("Missing core: " + ", ".join(cov["core_missing"]))
    div = report["diversity"]
    lines.append(
        f"Diversity: unique_programs={div['unique_valid_programs']} "
        f"archive_bins={div['archive_bins_observed']} families="
        + ", ".join(f"{k}:{v}" for k, v in div["families"].items())
    )
    if div.get("topologies"):
        lines.append(
            "Topologies: " + " ".join(f"{k}:{v}" for k, v in div["topologies"].items())
            + f" top10_duplicate_bins={div.get('top10_duplicate_bins', 0)}"
        )
    lin = report["lineage"]
    lines.append(
        f"Lineage: with_parent={lin['programs_with_parent']} mean_depth={lin['mean_depth']} "
        f"max_depth={lin['max_depth']} migrations={lin['migrations_events']} "
        f"moved={lin['migrations_moved']}"
    )
    if lin.get("island_record_counts"):
        lines.append(
            "Island records: "
            + " ".join(f"{k}:{v}" for k, v in lin["island_record_counts"].items())
        )

    ops = report.get("operators") or {}
    if ops:
        lines.append("Operators (from lineage):")
        for op, st in ops.items():
            fm = st.get("full_score_mean")
            fx = st.get("full_score_max")
            extra = (
                f" full_score_mean={fm:.3f} max={fx:.3f}"
                if fm is not None
                else ""
            )
            lines.append(
                f"  {op:28s} attempts={st['attempts']:4d} valid={st['valid']:4d} "
                f"proxy={st['proxy']:4d} full={st['full']:4d} full_valid={st['full_valid']:4d}"
                + extra
            )
    weights = run.get("operator_weights") or {}
    if weights:
        lines.append(
            "Operator weights: "
            + " ".join(f"{k}={v:.2f}" for k, v in sorted(weights.items()))
        )
    ws = run.get("operator_weight_stats") or {}
    if ws:
        if ws.get("allocation") == "bandit":
            lines.append(
                f"Operator posterior weights: n={ws['count']} mean={ws['mean']:.2f} "
                f"min={ws['min']:.2f} max={ws['max']:.2f}"
            )
        else:
            lines.append(
                f"Operator weight stats: n={ws['count']} mean={ws['mean']:.2f} "
                f"min={ws['min']:.2f} max={ws['max']:.2f} at_cap={ws['at_cap']} "
                f"at_floor={ws['at_floor']} (cap={ws['cap']:.2f}, floor={ws['floor']:.2f})"
            )
    bandit = run.get("operator_bandit_stats") or {}
    if bandit:
        lines.append(
            f"Operator bandit stats (prior={run.get('operator_bandit_prior', 1.0):.2f}):"
        )
        for op, st in sorted(
            bandit.items(),
            key=lambda kv: (-int(kv[1].get("attempts", 0)), kv[0]),
        ):
            if not st.get("attempts") and not st.get("full") and not st.get("confirmed"):
                continue
            lines.append(
                f"  {op:28s} attempts={st['attempts']:4d} "
                f"valid_rate={st.get('valid_rate') or 0.0:.2f} "
                f"full={st['full']:4d} full_yield={st.get('full_yield') or 0.0:.2f} "
                f"full_good={st['full_good']:4d} "
                f"confirmed={st['confirmed']:4d} "
                f"confirmed_yield={st.get('confirmed_yield') or 0.0:.2f} "
                f"confirmed_good={st['confirmed_good']:4d} "
                f"mean={st['posterior_mean']:.3f} unc={st['uncertainty']:.3f}"
            )
    if run.get("operator_attempt_entropy") is not None:
        lines.append(
            f"Operator attempt entropy (normalized): {run['operator_attempt_entropy']:.3f}"
        )
    auto_verified = run.get("auto_verified") or []
    if auto_verified:
        lines.append("Auto-verified special finalists:")
        for item in auto_verified:
            lines.append(
                f"  {item.get('hash')} full={float(item.get('full_score') or 0):.3f} "
                f"verified={float(item.get('verified_score') or 0):.3f} "
                f"delta={float(item.get('delta') or 0):+.3f}  {item.get('summary', '')}"
            )
    reasons = report.get("invalid_reasons") or {}
    if reasons:
        lines.append("Invalid reasons:")
        for msg, n in reasons.items():
            lines.append(f"  {n:4d}  {msg}")
    return "\n".join(lines)


__all__ = ["audit_run", "format_audit"]
