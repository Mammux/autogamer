"""Rule-space feature extraction and search coverage summaries."""

from __future__ import annotations

from typing import Any

EXPECTED_FEATURES = {
    "family:classic",
    "family:go",
    "family:pieces",
    "win:line",
    "win:group",
    "win:majority",
    "win:connect",
    "win:expr",
    "win:royal",
    "win:area",
    "win:goal",
    "win:territory",
    "mode:place",
    "mode:move",
    "mode:both",
    "mode:place_then_move",
    "mode:go",
    "mode:pieces",
    "mode:tempo",
    "capture:replacement",
    "capture:custodian",
    "capture:flip",
    "initial:corners",
    "initial:checker",
    "initial:pieces",
    "asymmetric",
    "pie_rule",
    "goal_mode:all",
    "goal_mode:any",
    "goal_mode:at_least",
    "regions",
    "action_points",
    "phases",
    "promotion",
    "displacement:push",
    "displacement:swap",
    "cooldown",
    "limited_uses",
    "royal_check",
    "relative_moves",
    "blocked",
    "scoring",
    "trigger_effects",
    "topology:hex",
    "topology:graph",
    "reserve",
    "chain_capture",
}


def record_features(record: dict[str, Any]) -> set[str]:
    """Return the mechanic/feature labels present in a program record."""
    prog = record.get("program") or {}
    if not isinstance(prog, dict):
        return set()
    board = prog.get("board") or {}
    setup = prog.get("setup") or {}
    players = prog.get("players") or []
    s0 = players[0] if players else {}
    s1 = players[1] if len(players) > 1 else s0
    feats: set[str] = set()
    mode = str(setup.get("mode", "place"))
    if mode == "pieces" or setup.get("pieces"):
        family = "pieces"
    elif mode == "go":
        family = "go"
    else:
        family = "classic"
    feats.add(f"family:{family}")
    feats.add(f"mode:{mode}")
    topology = str(board.get("topology", "square") or "square")
    if topology != "square":
        feats.add(f"topology:{topology}")
    if topology == "graph" and any(
        pl.get("win_type") == "connect" for pl in (s0, s1)
    ):
        feats.add("connect:custom_terminals")
    if topology == "graph" and any(
        pl.get("win_type") == "line" for pl in (s0, s1)
    ):
        feats.add("graph_line")
    for pl in (s0, s1):
        wt = pl.get("win_type")
        if wt:
            feats.add(f"win:{wt}")
        cap = pl.get("capture")
        if cap:
            feats.add(f"capture:{cap}")
        if pl.get("misere"):
            feats.add("misere")
        if pl.get("win_type") == "expr":
            feats.add("expr_objective")
        if pl.get("win_type") == "goal":
            gm = pl.get("goal_mode", "all")
            feats.add(f"goal_mode:{gm}")
    if s0 != s1:
        feats.add("asymmetric")
    if setup.get("pie_rule"):
        feats.add("pie_rule")
    if setup.get("initial", "none") != "none":
        feats.add(f"initial:{setup.get('initial')}")
    if setup.get("initial_pieces"):
        feats.add("initial:pieces")
    if board.get("blocked"):
        feats.add("blocked")
    if setup.get("regions"):
        feats.add("regions")
    if int(setup.get("action_points", 1) or 1) > 1:
        feats.add("action_points")
    if isinstance(setup.get("reserve"), dict):
        feats.add("reserve")
        if setup["reserve"].get("capture_to_reserve"):
            feats.add("capture_to_reserve")
    if setup.get("chain_capture"):
        feats.add("chain_capture")
    if setup.get("phases"):
        feats.add("phases")
    if setup.get("royal_check"):
        feats.add("royal_check")
    if mode == "go":
        feats.add(f"ko:{setup.get('ko_rule', 'simple')}")
        if setup.get("allow_suicide"):
            feats.add("suicide")
        if setup.get("komi"):
            feats.add("komi")
    for piece in setup.get("pieces") or []:
        if piece.get("royal"):
            feats.add("royal_piece")
        if piece.get("promotes_to"):
            feats.add("promotion")
        if piece.get("cooldown"):
            feats.add("cooldown")
        if piece.get("max_uses"):
            feats.add("limited_uses")
        for pat in piece.get("moves") or []:
            disp = str(pat.get("displacement", "none") or "none")
            if disp != "none":
                feats.add(f"displacement:{disp}")
            if pat.get("relative"):
                feats.add("relative_moves")
    if prog.get("scoring"):
        feats.add("scoring")
    effects = {
        str(eff.get("effect"))
        for t in (prog.get("triggers") or [])
        if isinstance(t, dict)
        for eff in (t.get("effects") or [])
        if isinstance(eff, dict) and eff.get("effect")
    }
    if effects:
        feats.add("trigger_effects")
        for eff_name in effects:
            feats.add(f"effect:{eff_name}")
    if prog.get("legality"):
        feats.add("legality")
    return feats


def feature_counts(records: list[dict[str, Any]]) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    seen: set[str] = set()
    programs = 0
    for rec in records:
        if not rec.get("valid"):
            continue
        h = str(rec.get("program_hash") or "")
        if h and h in seen:
            continue
        if h:
            seen.add(h)
        programs += 1
        for feat in record_features(rec):
            counts[feat] = counts.get(feat, 0) + 1
    return counts, programs


def coverage_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts, programs = feature_counts(records)
    expected = set(EXPECTED_FEATURES)
    found_core = sorted(expected & set(counts))
    missing = sorted(expected - set(counts))
    return {
        "programs": programs,
        "features": dict(sorted(counts.items())),
        "core_found": found_core,
        "core_missing": missing,
        "core_coverage": len(found_core) / max(1, len(expected)),
        "distinct_features": len(counts),
    }


def coverage_rarity(record: dict[str, Any], counts: dict[str, int]) -> float:
    feats = record_features(record)
    if not feats:
        return 1.0
    return sum(1.0 / (1.0 + float(counts.get(f, 0))) for f in feats) / len(feats)


__all__ = [
    "EXPECTED_FEATURES",
    "coverage_rarity",
    "coverage_summary",
    "feature_counts",
    "record_features",
]
