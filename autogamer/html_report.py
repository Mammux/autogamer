"""Generate a self-contained HTML leaderboard for a search run's top results."""

from __future__ import annotations

import html
import json
import os
from datetime import datetime
from typing import Any

from autogamer.eval.calibration import DEFAULT_INTERESTING_THRESHOLD
from autogamer.eval.evaluate import DEFAULT_WEIGHTS
from autogamer.search.store import RunStore

# Order matches the legend and the weighted score.
CRITERION_KEYS = ("depth", "skill", "balance", "decisiveness", "tension", "diversity")


def _clamp01(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v != v:  # NaN
        return 0.0
    return max(0.0, min(1.0, v))


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: Any) -> str:
    return f"{_clamp01(value) * 100:.0f}%"


def _weight_label(weight: float) -> str:
    pct = weight * 100.0
    if abs(pct - round(pct)) < 0.05:
        return f"{round(pct):.0f}%"
    return f"{pct:.1f}%"


def _fmt_value(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _definitions(depth_gain: float) -> list[dict[str, str]]:
    return [
        {
            "key": "depth",
            "name": "Depth",
            "short": "How many training rounds keep producing meaningful gains.",
            "long": (
                f"Each seed trains for a fixed number of rounds and gets an Elo rating from anchor, "
                f"ladder and gap matches. Rounds that set a new best rating at least {depth_gain:.0f} Elo above "
                f"the previous best are counted, averaged across seeds, and divided by rounds − 1. "
                f"Games the exact solver finishes only get 25% credit."
            ),
            "good": "Higher is better: long, steady improvement suggests a deeper game.",
        },
        {
            "key": "skill",
            "name": "Skill sensitivity",
            "short": "How often more training turns into wins — ideally 70–90%.",
            "long": (
                "The same seed's more-trained checkpoint plays less-trained checkpoints at three training "
                "gaps, with both seats and random openings. The fraction of games the stronger model wins "
                "is scored against a 70–90% target band, with linear falloff outside it. Draws count "
                "against the win rate and are reported separately."
            ),
            "good": "Sweet spot: 70–90% wins. Lower means luck or no edge; higher leaves little room for upsets.",
        },
        {
            "key": "balance",
            "name": "Balance",
            "short": "Neither seat has an overwhelming advantage under strong play.",
            "long": (
                "Final checkpoints from different seeds play each other with both seat assignments. "
                "The score is 1 − |X wins − O wins| / decisive games. If the solver proves a forced win "
                "for either seat, the score is capped at 0.25."
            ),
            "good": "1.00 means X and O win equally often under strong play.",
        },
        {
            "key": "decisiveness",
            "name": "Decisiveness",
            "short": "Strong play ends in wins rather than draws.",
            "long": (
                "1 − draw rate in strong-vs-strong games. When the exact solver proves perfect play is a "
                "draw (as in tic-tac-toe), the score is halved to reflect draw-dominated top play."
            ),
            "good": "Higher means fewer dead draws.",
        },
        {
            "key": "tension",
            "name": "Tension",
            "short": "Games stay undecided and the advantage swings.",
            "long": (
                "Uses the learned value head's trace during strong games: games that are not already "
                "decided at mid-game plus how often the evaluation crosses between positive and negative."
            ),
            "good": "Close, swingy games score high; early blowouts score low.",
        },
        {
            "key": "diversity",
            "name": "Diversity",
            "short": "Several openings are viable, not one memorised line.",
            "long": (
                "If the solver finishes the game, the fraction of legal first moves that are optimal. "
                "Otherwise, the fraction of legal first moves whose Q-value is within 0.1 of the best."
            ),
            "good": "Higher means more than one good way to start.",
        },
    ]


def _weights_from_record(rec: dict[str, Any] | None) -> dict[str, float]:
    raw = ((rec or {}).get("config") or {}).get("weights") or {}
    out: dict[str, float] = {}
    for key in CRITERION_KEYS:
        try:
            out[key] = float(raw.get(key, DEFAULT_WEIGHTS.get(key, 0.0)))
        except (TypeError, ValueError):
            out[key] = float(DEFAULT_WEIGHTS.get(key, 0.0))
    return out


def _criteria_scores(rec: dict[str, Any]) -> dict[str, float]:
    c = rec.get("criteria") or {}
    depth = c.get("depth") or {}
    depth_score = depth.get("score")
    if depth_score is None:
        depth_score = float(depth.get("frac") or 0.0) * float(depth.get("solved_factor") or 1.0)
    return {
        "depth": _clamp01(depth_score),
        "skill": _clamp01((c.get("skill") or {}).get("band_score", 0.0)),
        "balance": _clamp01((c.get("balance") or {}).get("score", 0.0)),
        "decisiveness": _clamp01((c.get("decisiveness") or {}).get("score", 0.0)),
        "tension": _clamp01((c.get("tension") or {}).get("score", 0.0)),
        "diversity": _clamp01((c.get("diversity") or {}).get("score", 0.0)),
    }


def _criterion_metric(key: str, rec: dict[str, Any]) -> str:
    c = rec.get("criteria") or {}
    training = rec.get("training") or {}
    solver = (rec.get("descriptors") or {}).get("solver") or {}
    if key == "depth":
        d = c.get("depth") or {}
        rounds = int(training.get("rounds") or len(d.get("mean_curve") or []) or 1)
        count = float(d.get("count") or 0.0)
        frac = _clamp01(d.get("frac", 0.0))
        text = f"{count:.1f} of {max(0, rounds - 1)} rounds improved · {frac * 100:.0f}% of available credit"
        if float(d.get("solved_factor") or 1.0) < 1.0:
            text += " · solved game discounted ×0.25"
        return text
    if key == "skill":
        s = c.get("skill") or {}
        wr = _clamp01(s.get("win_rate", 0.0))
        return (
            f"stronger model wins {wr * 100:.0f}% · W{s.get('wins', 0)} / L{s.get('losses', 0)} / "
            f"D{s.get('draws', 0)} · target 70–90%"
        )
    if key == "balance":
        b = c.get("balance") or {}
        text = (
            f"strong play: X {_pct(b.get('p0_win_rate', 0.0))} · O {_pct(b.get('p1_win_rate', 0.0))} · "
            f"draw {_pct(b.get('draw_rate', 0.0))}"
        )
        if b.get("solver_forced_win"):
            text += " · solver forced win caps at 0.25"
        return text
    if key == "decisiveness":
        d = c.get("decisiveness") or {}
        text = f"strong-play draw rate {_pct(d.get('draw_rate', 0.0))}"
        if solver.get("solved") and solver.get("value") == 0:
            text += " · perfect play is a draw, score halved"
        return text
    if key == "tension":
        t = c.get("tension") or {}
        return f"based on {t.get('games_with_trace', 0)} value-traced games · lead changes and not decided early"
    if key == "diversity":
        d = c.get("diversity") or {}
        opt = d.get("solver_optimal_fraction")
        if opt is not None:
            return f"{_pct(opt)} of first moves are optimal according to the solver"
        return f"{_pct(d.get('viable_fraction', 0.0))} of first moves are near-best by Q-value"
    return ""


def _curve_svg(curve: list[Any], index: int) -> str:
    pts: list[float] = []
    for v in curve or []:
        try:
            pts.append(float(v))
        except (TypeError, ValueError):
            continue
    if len(pts) < 2:
        return '<div class="no-chart">No learning curve recorded for this result.</div>'
    width, height = 520, 172
    pad_l, pad_r, pad_t, pad_b = 36, 16, 14, 24
    lo, hi = min(pts + [0.0]), max(pts + [0.0])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    span = hi - lo
    lo -= span * 0.08
    hi += span * 0.08
    n = len(pts)
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_at(i: int) -> float:
        return pad_l + i * plot_w / (n - 1)

    def y_at(v: float) -> float:
        return height - pad_b - (v - lo) / (hi - lo) * plot_h

    line_pts = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(pts))
    area = (
        f"M {x_at(0):.1f},{height - pad_b:.1f} "
        + " ".join(f"L {x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(pts))
        + f" L {x_at(n - 1):.1f},{height - pad_b:.1f} Z"
    )
    zero_y = y_at(0.0)
    grad_id = f"curve-fill-{index}"
    peak = max(pts)
    end = pts[-1]
    dots = "".join(
        f'<circle class="spark-dot" cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="{4.2 if i == n - 1 else 2.3}"/>'
        for i, v in enumerate(pts)
    )
    peak_idx = max(range(n), key=lambda i: pts[i])
    peak_dot = f'<circle class="spark-peak" cx="{x_at(peak_idx):.1f}" cy="{y_at(pts[peak_idx]):.1f}" r="3.2"/>'
    aria = _esc(
        f"Learning curve of mean Elo rating across {n} training rounds, from {pts[0]:.0f} "
        f"to {end:.0f}, peak {peak:.0f}, random = 0"
    )
    return (
        f'<div class="chart-wrap">'
        f'<svg class="spark" viewBox="0 0 {width} {height}" role="img" aria-label="{aria}">'
        f"<defs>"
        f'<linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#ffd166" stop-opacity="0.28"/>'
        f'<stop offset="100%" stop-color="#ffd166" stop-opacity="0"/>'
        f"</linearGradient>"
        f"</defs>"
        f'<line class="spark-zero" x1="{pad_l}" y1="{zero_y:.1f}" x2="{width - pad_r}" y2="{zero_y:.1f}"/>'
        f'<text class="spark-label" x="{width - pad_r - 2}" y="{zero_y - 5:.1f}" text-anchor="end">random = 0</text>'
        f'<path class="spark-area" d="{area}" fill="url(#{grad_id})"/>'
        f'<polyline class="spark-line" points="{line_pts}"/>'
        f"{dots}{peak_dot}"
        f'<text class="spark-label" x="{pad_l}" y="{height - 6}" text-anchor="start">round 0</text>'
        f'<text class="spark-label" x="{width - pad_r}" y="{height - 6}" text-anchor="end">round {n - 1}</text>'
        f'<text class="spark-label" x="{pad_l}" y="12" text-anchor="start">peak {peak:.0f}</text>'
        f"</svg></div>"
    )


def _mini_bars(scores: dict[str, float], defs: list[dict[str, str]], weights: dict[str, float]) -> str:
    parts = []
    for idx, d in enumerate(defs):
        key = d["key"]
        v = scores[key]
        tip = (
            f"{d['name']}: {d['short']} Score {v:.2f} of 1; weight {_weight_label(weights[key])}. "
            f"{d['long']}"
        )
        parts.append(
            f'<div class="mini c-{key}" title="{_esc(tip)}">'
            f'<div class="mini-top"><span>{_esc(d["name"])}</span>'
            f'<span class="mini-val">{v:.2f}</span></div>'
            f'<div class="mini-track"><div class="mini-fill" style="width: {v * 100:.1f}%; '
            f'animation-delay: {idx * 55}ms"></div></div>'
            f"</div>"
        )
    return "".join(parts)


def _criteria_rows(rec: dict[str, Any], scores: dict[str, float], defs: list[dict[str, str]], weights: dict[str, float]) -> str:
    rows = []
    for d in defs:
        key = d["key"]
        v = scores[key]
        w = weights[key]
        metric = _criterion_metric(key, rec)
        rows.append(
            f'<div class="crit-row c-{key}">'
            f'<div class="crit-row-head">'
            f'<span class="crit-dot"></span>'
            f'<span class="crit-row-name">{_esc(d["name"])}</span>'
            f'<span class="crit-row-weight">weight {_weight_label(w)}</span>'
            f'<span class="crit-row-contrib">+{v * w:.3f}</span>'
            f'<span class="crit-row-score">{v:.2f}</span>'
            f"</div>"
            f'<div class="crit-row-track"><div class="crit-row-fill" style="width: {v * 100:.1f}%"></div></div>'
            f'<p class="crit-row-metric">{_esc(metric)}</p>'
            f"</div>"
        )
    return "".join(rows)


def _solver_text(solver: dict[str, Any]) -> str:
    if not solver:
        return "not run"
    reason = solver.get("reason")
    if not solver.get("solved") and reason and "not supported" in str(reason):
        return str(reason)
    states = solver.get("states")
    state_txt = f"{int(states):,} states" if isinstance(states, (int, float)) else "unknown states"
    if solver.get("solved"):
        value = solver.get("value")
        if value == 0:
            outcome = "draw under perfect play"
        elif value == 1:
            outcome = "first player wins"
        elif value == -1:
            outcome = "second player wins"
        else:
            outcome = f"value {value}"
        return f"solved · {outcome} ({state_txt})"
    return f"unsolved within cap ({state_txt})"


def _facts(rec: dict[str, Any], verified_rec: dict[str, Any] | None = None) -> str:
    d = rec.get("descriptors") or {}
    training = rec.get("training") or {}
    random_stats = d.get("random") or {}
    solver = d.get("solver") or {}
    k = d.get("k")
    piece_mode = bool(d.get("piece_mode"))
    go_mode = bool(d.get("go_mode"))
    if go_mode:
        objective = f"area score (komi {float(d.get('komi') or 0.0):g})"
        mode_capture = "go / capture by liberties"
    elif piece_mode:
        objective = "royal capture"
        mode_capture = "pieces / capture by landing"
    else:
        objective = f"{d.get('win_type', '?')}" + (f" k={k}" if k not in (None, 0) and d.get("win_type") != "majority" else "")
        mode_capture = f"{d.get('mode', '?')} / {d.get('capture') or 'none'}"
    facts = [
        ("Board", str(d.get("board", "?"))),
        ("Objective", objective + (" · misère" if d.get("misere") else "")),
        ("Mode / capture", mode_capture),
        ("Solver", _solver_text(solver)),
        ("Strong-play length", f"{float(d.get('strong_mean_length') or 0.0):.1f} moves"),
        ("Random-play draw rate", _pct(random_stats.get("draw_rate", 0.0))),
        ("Training", f"{training.get('rounds', '?')} rounds × {training.get('seeds', '?')} seeds"),
        ("Fidelity", f"{rec.get('fidelity', '?')}" + (f" · {rec.get('duration_s')}s" if rec.get("duration_s") is not None else "")),
    ]
    if piece_mode:
        facts.append(
            (
                "Pieces",
                f"{len(d.get('piece_types') or [])} types · {d.get('initial_piece_count', 0)} starting pieces · "
                f"move limit {d.get('max_turns', '?')}",
            )
        )
    if go_mode:
        facts.append(
            (
                "Go rules",
                f"ko={d.get('ko_rule')} · suicide={'allowed' if d.get('allow_suicide') else 'forbidden'} · "
                f"{d.get('passes_to_end', 2)} passes end · move limit {d.get('max_turns', '?')}",
            )
        )
    if verified_rec is not None:
        v = verified_rec.get("verification") or {}
        facts.append(
            (
                "Deeper check",
                f"{float(verified_rec.get('score', 0.0)):.3f} vs {float(v.get('full_score', rec.get('score', 0.0))):.3f} · "
                f"rank {v.get('full_rank', '?')} → {v.get('verified_rank', '?')}",
            )
        )
    cal = rec.get("calibration") or {}
    if cal:
        facts.append(
            (
                "Calibration",
                f"v{cal.get('version', rec.get('calibration_version', '?'))} · "
                f"{cal.get('family', 'classic')} reliability "
                f"{float(cal.get('family_reliability', 1.0)):.2f} · "
                f"planning weight {float(cal.get('planning_weight', 0.0)):.2f}",
            )
        )
    return "".join(
        f'<div class="fact"><span>{_esc(label)}</span><strong>{_esc(value)}</strong></div>'
        for label, value in facts
    )


def _lineage_html(rec: dict[str, Any], lineage: dict[str, Any] | None) -> str:
    if not lineage:
        return ""
    parent = lineage.get("parent_hash")
    mutation = lineage.get("mutation") or {}
    if parent:
        changed = mutation.get("changed") or {}
        if isinstance(changed, dict) and changed:
            parts = []
            for field, values in changed.items():
                if isinstance(values, (list, tuple)) and len(values) == 2:
                    parts.append(f"{field}: {_fmt_value(values[0])} → {_fmt_value(values[1])}")
                else:
                    parts.append(f"{field}: {_fmt_value(values)}")
            detail = "; ".join(parts)
        else:
            detail = mutation.get("type", "mutated")
        return (
            f'<div class="lineage"><span class="lineage-label">Lineage</span>'
            f'child of <span class="chip mono">{_esc(parent)}</span>'
            f'<span>{_esc(detail)}</span></div>'
        )
    if mutation.get("type") == "random":
        return '<div class="lineage"><span class="lineage-label">Lineage</span>random program (no parent)</div>'
    return ""


def _result_card(
    rec: dict[str, Any],
    rank: int,
    defs: list[dict[str, str]],
    weights: dict[str, float],
    lineage: dict[str, Any] | None,
    verified_rec: dict[str, Any] | None = None,
) -> str:
    scores = _criteria_scores(rec)
    score = _clamp01(rec.get("score", 0.0))
    summary = _esc(rec.get("summary", "Unnamed program"))
    program_hash = _esc(rec.get("program_hash", ""))
    solver = (rec.get("descriptors") or {}).get("solver") or {}
    chips = [f'<span class="chip mono">{program_hash}</span>']
    if rec.get("interesting"):
        chips.append('<span class="chip good">Interesting</span>')
    if verified_rec is not None:
        chips.append('<span class="chip verified">✓ Verified</span>')
    if solver.get("solved"):
        chips.append('<span class="chip solved">Solver solved</span>')
    if rec.get("fidelity") and rec.get("fidelity") != "full":
        chips.append(f'<span class="chip">{_esc(rec.get("fidelity"))}</span>')

    curve = ((rec.get("criteria") or {}).get("depth") or {}).get("mean_curve") or []
    depth_min_gain = ((rec.get("config") or {}).get("depth_min_gain", 35))
    try:
        depth_min_gain = float(depth_min_gain)
    except (TypeError, ValueError):
        depth_min_gain = 35.0
    if len(curve) >= 2:
        chart_note = (
            f"Mean Elo across seeds over {len(curve)} checkpoints (random = 0). Rounds that beat the "
            f"previous best by ≥{depth_min_gain:.0f} Elo count toward depth."
        )
    else:
        chart_note = "No learning curve recorded for this result."

    open_attr = " open" if rank == 1 else ""
    top_class = f" top-{rank}" if rank <= 3 else ""
    rank_class = f"rank rank-{rank}" if rank <= 3 else "rank"
    return f"""
      <li>
        <details class="result{top_class}"{open_attr}>
          <summary>
            <span class="{rank_class}">#{rank}</span>
            <div class="result-main">
              <div class="result-top">
                <div class="result-title">
                  <h3>{summary}</h3>
                  <div class="chips">{''.join(chips)}</div>
                </div>
                <div class="score-box"><strong>{score:.3f}</strong><span>weighted score</span></div>
              </div>
              <div class="mini-grid">{_mini_bars(scores, defs, weights)}</div>
            </div>
            <span class="chevron" aria-hidden="true">▾</span>
          </summary>
          <div class="result-body">
            <div class="detail-grid">
              <div class="detail-card">
                <h4>Criteria breakdown</h4>
                {_criteria_rows(rec, scores, defs, weights)}
              </div>
              <div class="detail-card">
                <h4>Learning curve</h4>
                {_curve_svg(curve, rank)}
                <p class="chart-note">{_esc(chart_note)}</p>
                <h4>At a glance</h4>
                <div class="fact-grid">{_facts(rec, verified_rec)}</div>
                {_lineage_html(rec, lineage)}
              </div>
            </div>
          </div>
        </details>
      </li>"""


def _criteria_legend(defs: list[dict[str, str]], weights: dict[str, float]) -> str:
    cards = []
    for d in defs:
        cards.append(
            f'<article class="crit-card c-{d["key"]}">'
            f'<div class="crit-card-top"><span class="crit-dot"></span>'
            f'<h3>{_esc(d["name"])}</h3>'
            f'<span class="weight-chip">{_weight_label(weights[d["key"]])} weight</span></div>'
            f'<p class="crit-card-short">{_esc(d["short"])}</p>'
            f'<p class="crit-card-long">{_esc(d["long"])}</p>'
            f'<p class="crit-card-good"><span>Good:</span> {_esc(d["good"])}</p>'
            f"</article>"
        )
    return "".join(cards)


def render_report(
    run_dir: str,
    records: list[dict[str, Any]],
    meta: dict[str, Any],
    lineages: dict[str, dict[str, Any] | None] | None = None,
    generated_at: str | None = None,
    verified: dict[str, dict[str, Any]] | None = None,
    verification_meta: dict[str, Any] | None = None,
) -> str:
    """Render a self-contained HTML report from already-loaded top records."""
    lineages = lineages or {}
    verified = verified or {}
    generated_at = generated_at or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    first_cfg = (records[0].get("config") or {}) if records else {}
    weights = _weights_from_record(records[0] if records else None)
    threshold = float(
        first_cfg.get("interesting_threshold", DEFAULT_INTERESTING_THRESHOLD)
    )
    depth_gain = float(first_cfg.get("depth_min_gain", 35.0))
    defs = _definitions(depth_gain)

    run_name = meta.get("run_name") or os.path.basename(os.path.normpath(run_dir))
    showing_proxy = bool(meta.get("showing_proxy"))
    top_count = len(records)
    ledger = _criteria_legend(defs, weights)

    cards = "".join(
        _result_card(
            rec,
            idx + 1,
            defs,
            weights,
            lineages.get(rec.get("program_hash", "")),
            verified.get(rec.get("program_hash", "")),
        )
        for idx, rec in enumerate(records)
    )
    if cards:
        results_html = f'<ol class="results">{cards}</ol>'
        toggle_note = ""
    else:
        results_html = (
            '<div class="empty-state"><strong>No valid evaluations in this run yet.</strong>'
            "Run <code>autogamer search --out &lt;run_dir&gt;</code> until at least one full evaluation "
            "has been promoted, or check the directory path.</div>"
        )
        toggle_note = "hidden"
    proxy_notice = ""
    if showing_proxy:
        proxy_notice = (
            '<div class="notice">This run has no full evaluations yet, so the table below shows the '
            "top valid proxy screens instead.</div>"
        )
    verification_panel = ""
    if verification_meta and verification_meta.get("ranking_holds") is not None:
        holds = "yes" if verification_meta.get("ranking_holds") else "no"
        top_holds = "yes" if verification_meta.get("top_holds") else "no"
        verified_count = verification_meta.get("valid_verified", 0)
        considered = verification_meta.get("considered", 0)
        verification_panel = (
            '<div class="verification-panel">'
            '<div><span class="vp-label">Finalist verification</span>'
            "<strong>Top finalists were re-evaluated with a larger model, more seeds and more rounds.</strong></div>"
            '<div class="vp-stats">'
            f'<span class="vp-pill">Ranking holds: {holds}</span>'
            f'<span class="vp-pill">Top result holds: {top_holds}</span>'
            f'<span class="vp-pill">{verified_count}/{considered} valid</span>'
            "</div></div>"
        )

    best_score = meta.get("top_score", 0.0)
    top_label = f"Top {top_count} program" + ("" if top_count == 1 else "s") if top_count else "No programs yet"
    results_heading = f"Top {top_count} programs" if not showing_proxy else f"Top {top_count} proxy screens"
    interesting_count = meta.get("interesting", 0)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>Autogamer Report — {_esc(run_name)}</title>
  <style>
{_CSS}
  </style>
</head>
<body>
  <main class="page">
    <header class="hero">
      <p class="eyebrow">Autogamer run report</p>
      <h1>Rule Program <span class="accent">Leaderboard</span></h1>
      <p class="lede">
        The best rule programs found in <code>{_esc(run_name)}</code>. Each candidate was trained from scratch
        with a small self-play network and scored on six criteria. Click any card to unpack its
        measurements, learning curve and lineage.
      </p>
      <div class="stat-row">
        <div class="stat"><span class="stat-label">Full evaluations</span><strong>{meta.get("full", 0)}</strong>
          <small>{meta.get("valid_full", 0)} valid</small></div>
        <div class="stat"><span class="stat-label">Proxy screens</span><strong>{meta.get("proxy", 0)}</strong>
          <small>cheap pre-checks</small></div>
        <div class="stat"><span class="stat-label">Interesting</span><strong>{interesting_count}</strong>
          <small>score ≥ {threshold:.2f}</small></div>
        <div class="stat"><span class="stat-label">Best score</span><strong>{_clamp01(best_score):.3f}</strong>
          <small>{_esc(top_label)}</small></div>
      </div>
    </header>

    <section aria-labelledby="criteria-title">
      <div class="section-head">
        <div>
          <p class="eyebrow">Scoring guide</p>
          <h2 id="criteria-title">What the criteria mean</h2>
        </div>
        <p class="section-note">Every criterion produces a score from 0 to 1. The weighted score is their sum; a program is marked <strong>interesting</strong> at {threshold:.2f} or above.</p>
      </div>
      <div class="criteria-grid">{ledger}</div>
    </section>

    <section aria-labelledby="results-title">
      <div class="section-head">
        <div>
          <p class="eyebrow">Ranked by weighted score</p>
          <h2 id="results-title">{_esc(results_heading)}</h2>
        </div>
        <button type="button" class="ghost-btn" id="toggleAll" {toggle_note}>Expand all</button>
      </div>
      {proxy_notice}
      {verification_panel}
      {results_html}
    </section>

    <footer class="footer">
      <span>Generated by autogamer · {_esc(generated_at)}</span>
      <span>Criteria are heuristic and relative to the fixed learner; hover a criterion bar for a quick reminder.</span>
    </footer>
  </main>
  <script>
    (function () {{
      var btn = document.getElementById("toggleAll");
      if (!btn) return;
      var items = document.querySelectorAll("details.result");
      var open = false;
      btn.addEventListener("click", function () {{
        open = !open;
        for (var i = 0; i < items.length; i++) items[i].open = open;
        btn.textContent = open ? "Collapse all" : "Expand all";
      }});
    }})();
  </script>
</body>
</html>
"""


def generate_report(run_dir: str, out_path: str | None = None, top: int = 10) -> str:
    """Write a self-contained HTML leaderboard for a run; returns the output path."""
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    store = RunStore(run_dir)
    try:
        full_valid = store.records(fidelity="full", valid_only=True)
        verified_records = store.records(fidelity="verified", valid_only=True)
        verified_map = {r.get("program_hash", ""): r for r in verified_records}
        effective: list[dict[str, Any]] = []
        for r in full_valid:
            h = str(r.get("program_hash", ""))
            if h in verified_map:
                effective.append(verified_map[h])
                continue
            status = str((r.get("confirmation") or {}).get("status", ""))
            if status in ("pending", "failed", "unconfirmed"):
                continue
            effective.append(r)
        effective.sort(
            key=lambda r: (float(r.get("score", 0.0)), str(r.get("program_hash", ""))),
            reverse=True,
        )
        if effective:
            source = effective
            showing_proxy = False
        else:
            proxy_valid = store.records(fidelity="proxy", valid_only=True)
            proxy_valid.sort(
                key=lambda r: (float(r.get("score", 0.0)), str(r.get("program_hash", ""))),
                reverse=True,
            )
            source = proxy_valid
            showing_proxy = True
        records = source[: max(0, top)]
        meta = {
            "run_name": os.path.basename(os.path.normpath(run_dir)),
            "proxy": store.count("proxy"),
            "full": store.count("full"),
            "valid_full": len(full_valid),
            "interesting": sum(1 for r in effective if r.get("interesting")),
            "top_score": float(records[0].get("score", 0.0)) if records else 0.0,
            "showing_proxy": showing_proxy and bool(records),
        }
        lineages = {r.get("program_hash", ""): store.lineage(r.get("program_hash", "")) for r in records}
        verification_meta = store.get_meta("verification")
    finally:
        store.close()

    html_text = render_report(
        run_dir,
        records,
        meta,
        lineages,
        verified=verified_map,
        verification_meta=verification_meta,
    )
    if out_path is None:
        out_path = os.path.join(run_dir, "report.html")
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_text)
    return out_path


_CSS = r"""
:root {
  --bg: #080f1c;
  --panel: rgba(16, 27, 47, 0.84);
  --panel-2: rgba(255, 255, 255, 0.035);
  --line: rgba(148, 163, 184, 0.16);
  --line-strong: rgba(148, 163, 184, 0.3);
  --text: #e9eff9;
  --muted: #96a8c2;
  --faint: #6e809b;
  --x: #ff7b6c;
  --o: #58cfff;
  --gold: #ffd166;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  min-height: 100vh;
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  background:
    radial-gradient(1100px 700px at 8% -10%, rgba(42, 82, 148, 0.55) 0%, transparent 58%),
    radial-gradient(900px 700px at 100% 0%, rgba(93, 46, 128, 0.34) 0%, transparent 55%),
    radial-gradient(900px 600px at 50% 120%, rgba(20, 90, 95, 0.22) 0%, transparent 60%),
    var(--bg);
}
.page { max-width: 1120px; margin: 0 auto; padding: 40px 22px 54px; }
.hero { padding: 6px 0 4px; }
.eyebrow {
  margin: 0 0 7px;
  text-transform: uppercase;
  letter-spacing: 0.16em;
  font-size: 0.68rem;
  font-weight: 750;
  color: var(--faint);
}
.hero h1 {
  margin: 0;
  font-size: clamp(2rem, 4.4vw, 3rem);
  line-height: 1.03;
  letter-spacing: -0.04em;
  font-weight: 820;
}
.accent {
  background: linear-gradient(90deg, var(--x) 10%, var(--gold) 90%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.lede { max-width: 760px; margin: 13px 0 22px; color: var(--muted); font-size: 0.98rem; }
.lede code, .empty-state code {
  font-family: var(--mono);
  font-size: 0.86em;
  color: var(--text);
  background: rgba(255, 255, 255, 0.055);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 1px 5px;
  overflow-wrap: anywhere;
}
.stat-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.stat {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  padding: 13px 15px 12px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 14px;
  backdrop-filter: blur(10px);
}
.stat-label {
  color: var(--faint);
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  font-weight: 700;
}
.stat strong { font-size: 1.55rem; line-height: 1.15; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.stat small { color: var(--muted); font-size: 0.74rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.section-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  flex-wrap: wrap;
  margin: 36px 0 14px;
}
.section-head h2 { margin: 0; font-size: clamp(1.25rem, 2.4vw, 1.6rem); letter-spacing: -0.025em; }
.section-note { margin: 0; max-width: 470px; text-align: right; color: var(--faint); font-size: 0.8rem; line-height: 1.5; }
.section-note strong { color: var(--muted); }

/* criterion colours */
.c-depth { --c: #ffd166; }
.c-skill { --c: #ff7b6c; }
.c-balance { --c: #58cfff; }
.c-decisiveness { --c: #6ee7a8; }
.c-tension { --c: #b69cff; }
.c-diversity { --c: #ff9bd2; }
.crit-dot {
  flex: none;
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--c);
}

.criteria-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.crit-card {
  position: relative;
  overflow: hidden;
  padding: 16px 16px 14px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 16px;
  backdrop-filter: blur(10px);
}
.crit-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 3px;
  background: var(--c);
  opacity: 0.95;
}
.crit-card-top { display: flex; align-items: center; gap: 8px; margin-bottom: 9px; }
.crit-card h3 { margin: 0; font-size: 0.98rem; letter-spacing: -0.01em; }
.weight-chip {
  margin-left: auto;
  padding: 2px 7px;
  border: 1px solid var(--line);
  border-radius: 999px;
  font-family: var(--mono);
  font-size: 0.66rem;
  color: var(--muted);
  white-space: nowrap;
}
.crit-card-short { margin: 0 0 7px; font-size: 0.84rem; font-weight: 650; color: var(--text); }
.crit-card-long { margin: 0 0 9px; font-size: 0.78rem; line-height: 1.52; color: var(--muted); }
.crit-card-good { margin: 0; font-size: 0.74rem; line-height: 1.45; color: var(--faint); }
.crit-card-good span { color: var(--c); font-weight: 700; }

.ghost-btn {
  appearance: none;
  padding: 7px 12px;
  border: 1px solid var(--line-strong);
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.04);
  color: var(--text);
  font: inherit;
  font-size: 0.78rem;
  font-weight: 650;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s;
}
.ghost-btn:hover { background: rgba(255, 255, 255, 0.085); border-color: rgba(148, 163, 184, 0.46); }
.ghost-btn:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.ghost-btn[hidden] { display: none; }

.notice {
  margin: 0 0 14px;
  padding: 10px 13px;
  border: 1px solid rgba(255, 209, 102, 0.3);
  border-radius: 12px;
  background: rgba(255, 209, 102, 0.08);
  color: #ffe8b0;
  font-size: 0.8rem;
}
.empty-state {
  padding: 34px 22px;
  border: 1px dashed var(--line-strong);
  border-radius: 16px;
  background: var(--panel);
  text-align: center;
  color: var(--muted);
}
.empty-state strong { display: block; margin-bottom: 7px; color: var(--text); font-size: 1rem; }

.results { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 12px; }
.result {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 16px;
  overflow: hidden;
  backdrop-filter: blur(10px);
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.result:hover { border-color: var(--line-strong); }
.result.top-1 {
  border-color: rgba(255, 209, 102, 0.46);
  box-shadow: 0 0 0 1px rgba(255, 209, 102, 0.08), 0 18px 44px rgba(0, 0, 0, 0.24);
}
.result.top-2 { border-color: rgba(203, 213, 225, 0.36); }
.result.top-3 { border-color: rgba(205, 127, 50, 0.42); }
.result summary {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 14px 16px;
  cursor: pointer;
  list-style: none;
}
.result summary::-webkit-details-marker { display: none; }
.result summary:focus-visible { outline: 2px solid var(--gold); outline-offset: -2px; border-radius: 16px; }
.rank {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 42px;
  height: 42px;
  border: 1px solid var(--line);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.055);
  color: var(--muted);
  font-size: 0.9rem;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.rank-1 {
  border-color: transparent;
  background: linear-gradient(145deg, #ffe39a, #f0b429);
  color: #241a02;
  box-shadow: 0 0 22px rgba(255, 209, 102, 0.3);
}
.rank-2 { border-color: transparent; background: linear-gradient(145deg, #eef2f7, #a9b8cc); color: #141d2b; }
.rank-3 { border-color: transparent; background: linear-gradient(145deg, #f2c39a, #c47a3d); color: #251305; }
.result-main { flex: 1; min-width: 0; }
.result-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap; margin-bottom: 10px; }
.result-title { min-width: 0; }
.result-title h3 { margin: 0 0 5px; font-size: 0.97rem; font-weight: 650; line-height: 1.38; letter-spacing: -0.005em; overflow-wrap: anywhere; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip {
  padding: 2px 7px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.04);
  color: var(--muted);
  font-family: var(--mono);
  font-size: 0.66rem;
  white-space: nowrap;
}
.chip.mono { font-family: var(--mono); }
.chip.good {
  border-color: transparent;
  background: linear-gradient(90deg, #7cf0b2, #4fd690);
  color: #0c2217;
  font-family: inherit;
  font-size: 0.7rem;
  font-weight: 750;
  letter-spacing: 0.01em;
}
.chip.solved { border-color: rgba(255, 209, 102, 0.35); color: #ffe8b0; }
.chip.verified {
  border-color: rgba(110, 231, 168, 0.45);
  background: rgba(110, 231, 168, 0.1);
  color: #b9f5d7;
  font-family: inherit;
  font-size: 0.7rem;
  font-weight: 700;
}
.verification-panel {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  margin: 0 0 14px;
  padding: 12px 15px;
  border: 1px solid rgba(110, 231, 168, 0.24);
  border-radius: 14px;
  background: rgba(110, 231, 168, 0.055);
}
.verification-panel strong { display: block; font-size: 0.82rem; font-weight: 550; color: var(--muted); }
.vp-label {
  display: block;
  margin-bottom: 2px;
  color: #8ee9c0;
  font-size: 0.64rem;
  font-weight: 750;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.vp-stats { display: flex; flex-wrap: wrap; gap: 6px; }
.vp-pill {
  padding: 3px 9px;
  border: 1px solid rgba(110, 231, 168, 0.3);
  border-radius: 999px;
  background: rgba(8, 15, 28, 0.35);
  color: #c8f7e0;
  font-size: 0.71rem;
  font-weight: 600;
}
.score-box { flex: none; display: flex; flex-direction: column; align-items: flex-end; line-height: 1.05; }
.score-box strong { font-size: 1.55rem; font-weight: 820; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
.score-box span { margin-top: 3px; color: var(--faint); font-size: 0.62rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; }
.mini-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 9px; }
.mini { min-width: 0; }
.mini-top { display: flex; justify-content: space-between; gap: 4px; margin-bottom: 4px; color: var(--faint); font-size: 0.64rem; white-space: nowrap; }
.mini-top span:first-child { overflow: hidden; text-overflow: ellipsis; }
.mini-val { color: var(--muted); font-family: var(--mono); font-size: 0.62rem; }
.mini-track, .crit-row-track { height: 6px; border-radius: 999px; background: rgba(255, 255, 255, 0.07); overflow: hidden; }
.mini-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--c);
  transform-origin: left;
  animation: grow 0.7s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
.chevron {
  flex: none;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  color: var(--faint);
  font-size: 0.9rem;
  line-height: 1;
  transition: transform 0.2s ease, color 0.2s ease;
}
.result[open] .chevron { transform: rotate(180deg); color: var(--muted); }

.result-body {
  padding: 16px;
  border-top: 1px solid var(--line);
  background: rgba(5, 10, 20, 0.24);
  animation: reveal 0.25s ease;
}
@keyframes reveal { from { opacity: 0; transform: translateY(-3px); } to { opacity: 1; transform: none; } }
.detail-grid { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr); gap: 16px; align-items: start; }
.detail-card {
  padding: 14px 15px;
  background: rgba(255, 255, 255, 0.025);
  border: 1px solid var(--line);
  border-radius: 14px;
  min-width: 0;
}
.detail-card h4 {
  margin: 0 0 12px;
  color: var(--faint);
  font-size: 0.68rem;
  font-weight: 750;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.crit-row { margin-bottom: 12px; }
.crit-row:last-child { margin-bottom: 0; }
.crit-row-head { display: flex; align-items: baseline; gap: 7px; margin-bottom: 4px; font-size: 0.78rem; }
.crit-row-head .crit-dot { position: relative; top: -1px; width: 8px; height: 8px; }
.crit-row-name { font-weight: 650; color: var(--text); }
.crit-row-weight { color: var(--faint); font-family: var(--mono); font-size: 0.66rem; }
.crit-row-contrib { margin-left: auto; color: var(--faint); font-family: var(--mono); font-size: 0.66rem; }
.crit-row-score { width: 2.2em; text-align: right; color: var(--text); font-family: var(--mono); font-size: 0.74rem; }
.crit-row-track { margin-bottom: 5px; }
.crit-row-fill { height: 100%; border-radius: 999px; background: var(--c); }
.crit-row-metric { margin: 0; color: var(--muted); font-size: 0.72rem; line-height: 1.48; overflow-wrap: anywhere; }

.chart-wrap {
  padding: 8px 8px 3px;
  margin-bottom: 8px;
  border: 1px solid rgba(255, 255, 255, 0.05);
  border-radius: 12px;
  background: rgba(8, 15, 28, 0.55);
}
.spark { display: block; width: 100%; height: auto; overflow: visible; }
.spark-line { fill: none; stroke: var(--gold); stroke-width: 2.4; stroke-linejoin: round; stroke-linecap: round; }
.spark-zero { stroke: rgba(148, 163, 184, 0.38); stroke-width: 1; stroke-dasharray: 3 4; }
.spark-dot { fill: #fff1c9; stroke: rgba(8, 15, 28, 0.9); stroke-width: 1; }
.spark-peak { fill: var(--x); stroke: rgba(8, 15, 28, 0.9); stroke-width: 1; }
.spark-label { fill: var(--faint); font-family: var(--mono); font-size: 10px; }
.no-chart { padding: 26px 8px; text-align: center; color: var(--faint); font-size: 0.76rem; }
.chart-note { margin: 2px 0 13px; color: var(--faint); font-size: 0.71rem; line-height: 1.48; }
.fact-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.fact {
  min-width: 0;
  padding: 8px 10px;
  border: 1px solid rgba(255, 255, 255, 0.045);
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.03);
}
.fact span {
  display: block;
  margin-bottom: 2px;
  color: var(--faint);
  font-size: 0.6rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.fact strong { display: block; color: var(--text); font-size: 0.77rem; font-weight: 600; line-height: 1.36; overflow-wrap: anywhere; }
.lineage {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
  margin-top: 12px;
  padding-top: 12px;
  border-top: 1px dashed var(--line);
  color: var(--muted);
  font-size: 0.74rem;
  line-height: 1.5;
}
.lineage-label { color: var(--faint); font-size: 0.62rem; font-weight: 750; letter-spacing: 0.1em; text-transform: uppercase; }

.footer {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 32px;
  padding-top: 18px;
  border-top: 1px solid var(--line);
  color: var(--faint);
  font-size: 0.73rem;
  line-height: 1.6;
}

@media (max-width: 900px) {
  .criteria-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .detail-grid { grid-template-columns: 1fr; }
  .mini-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); row-gap: 10px; }
  .stat-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .section-note { text-align: left; }
}
@media (max-width: 620px) {
  .page { padding: 24px 13px 36px; }
  .criteria-grid { grid-template-columns: 1fr; }
  .result summary { gap: 10px; padding: 12px; align-items: flex-start; }
  .rank { width: 34px; height: 34px; font-size: 0.8rem; }
  .mini-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .score-box strong { font-size: 1.3rem; }
  .stat strong { font-size: 1.35rem; }
  .fact-grid { grid-template-columns: 1fr; }
  .chart-wrap { padding: 4px 4px 0; }
  .detail-card { padding: 12px; }
  .result-body { padding: 12px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; transition-duration: 0.01ms !important; }
}
"""
