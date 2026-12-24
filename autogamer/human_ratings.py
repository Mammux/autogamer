"""Human playtest ratings: normalization, summaries and weight calibration."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

CRITERIA_ORDER = ("depth", "skill", "balance", "decisiveness", "tension", "diversity")
FAIRNESS_VALUES = ("balanced", "first", "second")
VERDICT_VALUES = ("just_right", "too_random", "too_solved", "too_complex")


def normalize_rating(data: dict[str, Any]) -> dict[str, Any]:
    """Validate and clean one rating record (raises ValueError on bad input)."""
    if not isinstance(data, dict):
        raise ValueError("rating must be a JSON object")
    h = data.get("program_hash") or data.get("ruleset_hash")
    if not isinstance(h, str) or not h.strip():
        raise ValueError("rating needs a non-empty program_hash")
    enjoyment = data.get("enjoyment")
    if isinstance(enjoyment, str) and enjoyment.strip() == "":
        enjoyment = None
    if enjoyment is not None:
        try:
            enjoyment = int(enjoyment)
        except (TypeError, ValueError) as exc:
            raise ValueError("enjoyment must be an integer from 1 to 5") from exc
        if not (1 <= enjoyment <= 5):
            raise ValueError("enjoyment must be between 1 and 5")
    fairness = data.get("fairness")
    if isinstance(fairness, str) and fairness.strip() == "":
        fairness = None
    if fairness is not None and fairness not in FAIRNESS_VALUES:
        raise ValueError(f"fairness must be one of {FAIRNESS_VALUES}")
    verdict = data.get("verdict")
    if isinstance(verdict, str) and verdict.strip() == "":
        verdict = None
    if verdict is not None and verdict not in VERDICT_VALUES:
        raise ValueError(f"verdict must be one of {VERDICT_VALUES}")
    would = data.get("would_play_again")
    if isinstance(would, str):
        would = would.strip().lower() in ("1", "true", "yes", "y")
    else:
        would = bool(would) if would is not None else False
    comment = data.get("comment") or ""
    if not isinstance(comment, str):
        comment = str(comment)
    comment = comment.strip()[:500]
    updated_at = data.get("updated_at")
    if not isinstance(updated_at, (int, float)):
        updated_at = time.time()
    return {
        "program_hash": h.strip(),
        "enjoyment": enjoyment,
        "would_play_again": would,
        "fairness": fairness,
        "verdict": verdict,
        "comment": comment,
        "updated_at": updated_at,
    }


def summarize_ratings(ratings: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a list of ratings for one ruleset."""
    if not ratings:
        return {
            "count": 0,
            "enjoyment_avg": None,
            "would_play_again_rate": None,
            "fairness": {},
            "verdict": {},
        }
    enjoyment = [int(r["enjoyment"]) for r in ratings if r.get("enjoyment") is not None]
    would = [bool(r.get("would_play_again")) for r in ratings]
    fairness: dict[str, int] = {}
    verdict: dict[str, int] = {}
    for r in ratings:
        f = r.get("fairness")
        if f:
            fairness[f] = fairness.get(f, 0) + 1
        v = r.get("verdict")
        if v:
            verdict[v] = verdict.get(v, 0) + 1
    return {
        "count": len(ratings),
        "enjoyment_avg": float(np.mean(enjoyment)) if enjoyment else None,
        "enjoyment_counts": {
            str(v): enjoyment.count(v) for v in sorted(set(enjoyment))
        },
        "would_play_again_rate": float(np.mean(would)),
        "fairness": fairness,
        "verdict": verdict,
        "comments": [r.get("comment", "") for r in ratings if r.get("comment")],
    }


def _criteria_row(record: dict[str, Any]) -> list[float] | None:
    c = record.get("criteria") or {}
    if not c:
        return None
    row: list[float] = []
    for name in CRITERIA_ORDER:
        entry = c.get(name) or {}
        val = entry.get("score")
        if val is None and name == "skill":
            val = entry.get("band_score")
        try:
            row.append(float(val))
        except (TypeError, ValueError):
            row.append(0.0)
    return row


def calibrate_weights(
    records: list[dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit criteria weights to human enjoyment ratings with ridge regression.

    ``summaries`` maps ruleset hash to a rating summary containing
    ``enjoyment_avg`` (1..5).  Returns normalized non-negative weights plus
    correlations and fit diagnostics; if there is no data, returns empty weights.
    """
    xs: list[list[float]] = []
    ys: list[float] = []
    hashes: list[str] = []
    for rec in records:
        if not rec.get("valid"):
            continue
        h = rec.get("program_hash", "")
        summary = summaries.get(h)
        if not summary or summary.get("enjoyment_avg") is None:
            continue
        row = _criteria_row(rec)
        if row is None:
            continue
        xs.append(row)
        ys.append((float(summary["enjoyment_avg"]) - 1.0) / 4.0)
        hashes.append(h)
    n = len(xs)
    if n == 0:
        return {
            "weights": {},
            "samples": 0,
            "method": "ridge",
            "alpha": alpha,
            "hashes": [],
            "message": "no rated evaluations found",
        }
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    corr: dict[str, float | None] = {}
    for j, name in enumerate(CRITERIA_ORDER):
        col = x[:, j]
        if n >= 2 and float(np.std(col)) > 1e-9 and float(np.std(y)) > 1e-9:
            corr[name] = float(np.corrcoef(col, y)[0, 1])
        else:
            corr[name] = None
    reg = alpha * np.eye(x.shape[1])
    w = np.linalg.solve(x.T @ x + reg, x.T @ y)
    w = np.clip(w, 0.0, None)
    if float(w.sum()) <= 1e-9:
        # No positive joint signal: fall back to normalized positive
        # correlations, or uniform weights if even those are absent.
        pos = np.array(
            [max(0.0, corr[name] or 0.0) for name in CRITERIA_ORDER], dtype=float
        )
        if float(pos.sum()) <= 1e-9:
            pos = np.ones(len(CRITERIA_ORDER), dtype=float)
        w = pos
    w = w / w.sum()
    pred = x @ w
    mae = float(np.mean(np.abs(pred - y)))
    return {
        "weights": {name: round(float(val), 4) for name, val in zip(CRITERIA_ORDER, w)},
        "samples": n,
        "method": "ridge",
        "alpha": alpha,
        "correlations": {k: (round(v, 4) if v is not None else None) for k, v in corr.items()},
        "in_sample_mae": round(mae, 4),
        "hashes": hashes,
        "message": "ridge fit on human enjoyment (1..5 normalized to 0..1)",
    }
