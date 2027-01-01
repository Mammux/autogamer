"""Human-readable formatting of evaluations, archive tables and game replays."""

from __future__ import annotations

from typing import Any

from autogamer.engine.game import DRAW, ONGOING, CompiledRules, State, decode_action, initial_state, step


def format_board(compiled: CompiledRules, state: State) -> str:
    lines: list[str] = []
    piece_mode = bool(getattr(compiled, "piece_mode", False))
    for y in range(compiled.h):
        row = []
        for x in range(compiled.w):
            c = y * compiled.w + x
            bit = 1 << c
            if compiled.blocked_mask & bit:
                row.append("#")
            elif piece_mode:
                token = "."
                for t, pid in enumerate(compiled.piece_ids):
                    if state.pieces0[t] & bit:
                        token = pid
                        break
                    if state.pieces1[t] & bit:
                        token = pid.lower() if len(pid) == 1 else pid
                        break
                row.append(token)
            elif state.p0 & bit:
                row.append("X")
            elif state.p1 & bit:
                row.append("O")
            else:
                row.append(".")
        lines.append(" ".join(row))
    if state.result == DRAW:
        res = "draw"
    elif state.result == 0:
        res = "X wins"
    elif state.result == 1:
        res = "O wins"
    else:
        res = "ongoing"
    lines.append(f"turn={'X' if state.turn == 0 else 'O'} ply={state.ply} result={res}")
    return "\n".join(lines)


def _coord(compiled: CompiledRules, cell: int) -> str:
    return f"({cell % compiled.w},{cell // compiled.w})"


def format_game(compiled: CompiledRules, game: dict[str, Any], show_boards: bool = True) -> str:
    st = initial_state(compiled)
    out = [format_board(compiled, st)] if show_boards else []
    for i, a in enumerate(game.get("actions", []), start=1):
        kind, x, y = decode_action(compiled, int(a))
        player = "X" if st.turn == 0 else "O"
        if kind == "place":
            desc = f"{player} places at {_coord(compiled, x)}"
        elif kind == "move":
            desc = f"{player} moves {_coord(compiled, x)} -> {_coord(compiled, y)}"
        elif kind == "pass":
            desc = f"{player} passes"
        else:
            desc = f"{player} swaps sides (pie rule)"
        st = step(compiled, st, int(a))
        out.append(f"{i:2d}. {desc}")
        if show_boards:
            out.append(format_board(compiled, st))
    if not show_boards:
        out.append(f"result: {format_board(compiled, st).splitlines()[-1]}")
    return "\n".join(out)


def format_record(rec: dict[str, Any], detailed: bool = True) -> str:
    lines: list[str] = []
    lines.append(f"{rec.get('summary', '')}  [{rec.get('program_hash', '')}]")
    lines.append(
        f"fidelity={rec.get('fidelity')} valid={rec.get('valid')} "
        f"score={rec.get('score', 0.0):.3f} interesting={rec.get('interesting', False)}"
    )
    if not rec.get("valid"):
        for e in rec.get("errors", []):
            lines.append(f"  invalid: {e}")
        return "\n".join(lines)
    cal = rec.get("calibration") or {}
    if cal:
        lines.append(
            f"calibration=v{cal.get('version', rec.get('calibration_version', '?'))} "
            f"family={cal.get('family', 'classic')} "
            f"reliability={float(cal.get('family_reliability', 1.0)):.2f} "
            f"planning_weight={float(cal.get('planning_weight', 0.0)):.2f} "
            f"threshold={float(cal.get('interesting_threshold', 0.0)):.3f}"
        )
    c = rec["criteria"]
    d = rec["descriptors"]
    depth = c["depth"]
    skill = c["skill"]
    bal = c["balance"]
    lines.append("criteria:")
    lines.append(
        f"  depth        score={depth['score']:.2f}  improving_rounds={depth['count']:.1f} "
        f"of {rec['training']['rounds'] - 1}  (per-seed {depth['per_seed_counts']}, "
        f"robust={depth.get('robust', False)}, solved_factor={depth['solved_factor']})"
    )
    ci = skill.get("ci95")
    ci_txt = f" CI95=[{ci[0] * 100:.0f}%, {ci[1] * 100:.0f}%]" if ci else ""
    lines.append(
        f"  skill        score={skill['band_score']:.2f}  stronger wins {skill['win_rate']*100:.1f}% "
        f"(W{skill['wins']}/L{skill['losses']}/D{skill['draws']}, band 70-90%,{ci_txt})"
    )
    lines.append(
        f"  balance      score={bal['score']:.2f}  strong-play X={bal['p0_win_rate']:.2f} "
        f"O={bal['p1_win_rate']:.2f} draw={bal['draw_rate']:.2f} forced_win={bal['solver_forced_win']}"
    )
    lines.append(f"  decisiveness score={c['decisiveness']['score']:.2f}  draw_rate={c['decisiveness']['draw_rate']:.2f}")
    ten = c["tension"]
    lines.append(
        f"  tension      score={ten['score']:.2f}  (traced games {ten['games_with_trace']}, "
        f"lead_changes={ten.get('mean_lead_changes', 0):.1f}, "
        f"comebacks={ten.get('comeback_rate', 0):.2f})"
    )
    div = c["diversity"]
    lines.append(
        f"  diversity    score={div['score']:.2f}  viable_openings={div['viable_fraction']:.2f} "
        f"solver_optimal={div['solver_optimal_fraction']} "
        f"unique_states={div.get('unique_state_ratio', 0):.2f}"
    )
    usage = d.get("rule_usage")
    if usage:
        dead = ", ".join(usage.get("dead", [])) or "none"
        lines.append(
            f"  utilization  multiplier={rec.get('utilization_multiplier', 1.0):.2f}  "
            f"live={usage.get('declared', [])}  dead={dead}  "
            f"(exercised {usage.get('exercised_fraction', 1.0) * 100:.0f}%)"
        )
    if detailed:
        curve = depth["mean_curve"]
        lines.append("learning curve (mean Elo, random=0):")
        lines.append("  " + " ".join(f"{x:.0f}" for x in curve))
        sv = d["solver"]
        lines.append(
            f"solver: solved={sv['solved']} value={sv['value']} states={sv['states']} "
            f"optimal_actions={sv['optimal_actions']}"
        )
        rnd = d.get("random", {})
        lines.append(
            f"random playouts: mean_len={rnd.get('mean_length', 0):.1f} draw={rnd.get('draw_rate', 0):.2f} "
            f"branching={rnd.get('mean_branching', 0):.1f} hit_limit={rnd.get('hit_limit_rate', 0):.2f}"
        )
        lines.append(f"strong-play mean length: {d.get('strong_mean_length', 0):.1f}")
        cx = d.get("complexity")
        if cx:
            lines.append(
                f"rule complexity: {cx.get('label')} (score {cx.get('score')}, "
                f"features {', '.join(cx.get('features') or []) or 'none'})"
            )
        rp = d.get("rule_program")
        if rp:
            lines.append(
                f"rule program: {rp.get('schema')} v{rp.get('version')} hash={rp.get('hash')}"
            )
        triggers = (d.get("rule_usage") or {}).get("triggers_declared")
        if triggers:
            fired = (d.get("rule_usage") or {}).get("triggers_fired") or []
            lines.append(
                f"program triggers: fired {', '.join(fired) or 'none'} of {', '.join(triggers)}"
            )
        sv = d.get("search_verification")
        if isinstance(sv, dict):
            skill = sv.get("skill") or {}
            lift = sv.get("lift") or {}
            lines.append(
                f"search verification ({sv.get('sims', 0)} sims): "
                f"skill win={float(skill.get('win_rate', 0.0)):.2f} "
                f"search-vs-raw={float(lift.get('search_win_rate', 0.0)):.2f} "
                f"decision_change={float(sv.get('decision_change_rate', 0.0)):.2f}"
            )
    return "\n".join(lines)


def format_show_table(
    records: list[dict[str, Any]],
    verified: dict[str, dict[str, Any]] | set[str] | None = None,
    ratings: dict[str, dict[str, Any]] | None = None,
) -> str:
    verified_hashes = set(verified.keys()) if isinstance(verified, dict) else set(verified or ())
    show_ratings = ratings is not None
    rating_head = f" {'human':>9} " if show_ratings else ""
    header = (
        f"{'rank':>4} {'score':>6} {'ver':>3} {'depth':>5} {'skillW':>6} {'balance':>7} "
        f"{'dec':>5} {'ten':>5} {'div':>5} {rating_head}{'hash':<12} summary"
    )
    lines = [header, "-" * len(header)]
    for i, rec in enumerate(records, start=1):
        h = rec.get("program_hash", "")
        mark = "✓" if h in verified_hashes else ""
        human = ""
        if show_ratings:
            r = (ratings or {}).get(h)
            if r and r.get("count"):
                avg = r.get("enjoyment_avg")
                human = (
                    f"{avg:.1f}★({r['count']})"
                    if avg is not None
                    else f"({r['count']})"
                )
            else:
                human = "-"
            human = f" {human:>9}"
        if not rec.get("valid"):
            lines.append(
                f"{i:>4} {'0.000':>6} {mark:>3}  invalid      {human} {h:<12} {rec.get('summary','')}"
            )
            continue
        c = rec.get("criteria") or {}
        depth = c.get("depth") or {}
        skill = c.get("skill") or {}
        bal = c.get("balance") or {}
        dec = c.get("decisiveness") or {}
        ten = c.get("tension") or {}
        div = c.get("diversity") or {}
        lines.append(
            f"{i:>4} {rec.get('score', 0.0):>6.3f} {mark:>3} {float(depth.get('count', 0.0)):>5.1f} "
            f"{float(skill.get('win_rate', 0.0)):>6.2f} {float(bal.get('score', 0.0)):>7.2f} "
            f"{float(dec.get('score', 0.0)):>5.2f} {float(ten.get('score', 0.0)):>5.2f} "
            f"{float(div.get('score', 0.0)):>5.2f}{human} {h:<12} {rec.get('summary','')}"
        )
    return "\n".join(lines)


def format_benchmark_markdown(records: list[dict[str, Any]]) -> str:
    """Markdown benchmark table generated from evaluated records."""
    lines = [
        "| rank | score | depth | skill W | balance | dec | tension | div | ruleset |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, rec in enumerate(records, start=1):
        c = rec.get("criteria") or {}
        depth = c.get("depth") or {}
        skill = c.get("skill") or {}
        bal = c.get("balance") or {}
        dec = c.get("decisiveness") or {}
        ten = c.get("tension") or {}
        div = c.get("diversity") or {}
        name = rec.get("benchmark_name") or rec.get("summary") or rec.get("program_hash", "")
        summary = rec.get("summary", "")
        label = f"`{name}`" + (f" — {summary}" if name != summary and summary else "")
        lines.append(
            f"| {i} | {float(rec.get('score', 0.0)):.3f} | "
            f"{float(depth.get('count', 0.0)):.1f} | "
            f"{float(skill.get('win_rate', 0.0)):.2f} | "
            f"{float(bal.get('score', 0.0)):.2f} | "
            f"{float(dec.get('score', 0.0)):.2f} | "
            f"{float(ten.get('score', 0.0)):.2f} | "
            f"{float(div.get('score', 0.0)):.2f} | {label} |"
        )
    cal = (records[0].get("calibration") or {}) if records else {}
    if cal:
        lines.append("")
        lines.append(
            f"Calibration v{cal.get('version', '?')}: "
            f"interesting threshold {float(cal.get('interesting_threshold', 0.0)):.3f}, "
            f"planning weight {float(cal.get('planning_weight', 0.0)):.2f}, "
            f"confidence z {float(cal.get('confidence_z', 0.0)):.2f}."
        )
    return "\n".join(lines)


def format_verification_table(records: list[dict[str, Any]]) -> str:
    header = (
        f"{'vrank':>5} {'full':>6} {'verified':>8} {'delta':>7} {'rank':>7} "
        f"{'hash':<12} summary"
    )
    lines = [header, "-" * len(header)]
    ordered = sorted(
        records,
        key=lambda r: (
            r.get("verification", {}).get("verified_rank") is None,
            r.get("verification", {}).get("verified_rank") or 10**9,
        ),
    )
    for rec in ordered:
        v = rec.get("verification") or {}
        h = rec.get("program_hash", "")
        if not rec.get("valid"):
            lines.append(f"{'—':>5} {v.get('full_score', 0.0):>6.3f} {'invalid':>8} {'':>7} {'':>7} {h:<12} {rec.get('summary','')}")
            continue
        vrank = v.get("verified_rank")
        full_rank = v.get("full_rank")
        rank_txt = f"{full_rank}→{vrank}" if vrank is not None else f"{full_rank}→–"
        lines.append(
            f"{vrank if vrank is not None else '—':>5} {v.get('full_score', 0.0):>6.3f} "
            f"{rec.get('score', 0.0):>8.3f} {v.get('delta', 0.0):>+7.3f} {rank_txt:>7} "
            f"{h:<12} {rec.get('summary','')}"
        )
    return "\n".join(lines)


def format_verification_summary(meta: dict[str, Any] | None) -> str:
    if not meta or meta.get("ranking_holds") is None:
        return ""
    holds = "yes" if meta.get("ranking_holds") else "no"
    top_holds = "yes" if meta.get("top_holds") else "no"
    return (
        f"verification ranking holds: {holds} (top result holds: {top_holds}) · "
        f"{meta.get('valid_verified', 0)}/{meta.get('considered', 0)} finalists valid"
    )
