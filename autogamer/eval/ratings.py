"""Bradley-Terry / Elo ratings from a sparse set of match results."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

_SCALE = math.log(10.0) / 400.0  # Elo difference -> logit


def fit_elo(
    matches: Iterable[dict],
    anchor_shift: str | None = "random",
    prior_score: float = 0.5,
) -> dict[str, float]:
    """Fit Elo ratings from matches ``{a, b, wins_a, wins_b, draws}``.

    Draws count as half a win for both sides.  Each player also gets a weak
    pseudo-match (``prior_score`` wins out of 1 game) against a virtual rating-0
    opponent so undefeated players stay finite.  If ``anchor_shift`` appears in
    the data, all ratings are shifted so that anchor sits at 0.
    """
    matches = [
        m for m in matches if (m["wins_a"] + m["wins_b"] + m["draws"]) > 0
    ]
    ids = sorted({m["a"] for m in matches} | {m["b"] for m in matches})
    if not ids:
        return {}
    idx = {name: i for i, name in enumerate(ids)}
    n = len(ids)

    # Newton-Raphson: ratings start at 0; each player also has a weak pseudo-game
    # (prior_score wins out of 1) against a virtual rating-0 opponent.
    r = np.zeros(n, dtype=float)
    for _ in range(100):
        g = np.zeros(n, dtype=float)
        h = np.zeros((n, n), dtype=float)
        for i in range(n):
            p = 1.0 / (1.0 + math.exp(-_SCALE * r[i]))
            g[i] += _SCALE * (prior_score - p)
            h[i, i] -= _SCALE * _SCALE * p * (1.0 - p)
        for m in matches:
            i, j = idx[m["a"]], idx[m["b"]]
            games = m["wins_a"] + m["wins_b"] + m["draws"]
            score_a = m["wins_a"] + 0.5 * m["draws"]
            p = 1.0 / (1.0 + math.exp(-_SCALE * (r[i] - r[j])))
            diff = _SCALE * (score_a - games * p)
            g[i] += diff
            g[j] -= diff
            w = _SCALE * _SCALE * games * p * (1.0 - p)
            h[i, i] -= w
            h[j, j] -= w
            h[i, j] += w
            h[j, i] += w
        h_neg = -h + 1e-8 * np.eye(n)
        try:
            step_vec = np.linalg.solve(h_neg, g)
        except np.linalg.LinAlgError:
            step_vec = np.linalg.lstsq(h_neg, g, rcond=None)[0]
        if np.max(np.abs(step_vec)) > 800:
            step_vec = step_vec * (800 / np.max(np.abs(step_vec)))
        r += step_vec
        if np.max(np.abs(step_vec)) < 1e-7:
            break
    if anchor_shift is not None and anchor_shift in idx:
        r = r - r[idx[anchor_shift]]
    return {name: float(r[i]) for name, i in idx.items()}


def match_record(a: str, b: str, result: dict) -> dict:
    """Convert a play_games result (A's perspective) into a match record."""
    return {
        "a": a,
        "b": b,
        "wins_a": int(result["a_wins"]),
        "wins_b": int(result["b_wins"]),
        "draws": int(result["draws"]),
    }
