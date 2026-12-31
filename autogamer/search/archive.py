"""Quality-diversity archive of full evaluations.

Bins combine structural family descriptors with coarse behavioural descriptors
(strong-play game length and draw rate), plus a finer behavioural signature
(utilization pattern, tension bucket and state diversity) so the search keeps
incumbents from several styles of game instead of only the highest-scoring
family.  The archive also tracks the Pareto front over the six evaluation
criteria so parent selection can draw from different trade-off fronts.
"""

from __future__ import annotations

import math
from typing import Any

from autogamer.rules.expr import primitive_names

CRITERIA_ORDER = ("depth", "skill", "balance", "decisiveness", "tension", "diversity")


def descriptor(record: dict[str, Any]) -> str:
    """Coarse structural/behavioural descriptor used as a quality-diversity bin."""
    prog = record.get("program") or {}
    board = prog.get("board") or {}
    setup = prog.get("setup") or {}
    players = prog.get("players") or []
    s0 = players[0] if players else {}
    s1 = players[1] if len(players) > 1 else s0
    w, h = int(board.get("width", 3)), int(board.get("height", 3))
    win_type = s0.get("win_type", "line")
    k = s0.get("k", 0) if win_type != "majority" else "maj"
    mode = setup.get("mode", "place")
    has_movement = "no" if mode == "place" else "yes"
    capture = s0.get("capture") or "none"
    initial = setup.get("initial", "none")
    misere = "misere" if s0.get("misere") else "normal"
    pie = "pie" if setup.get("pie_rule") else "nopie"
    asymmetric = "asym" if s0 != s1 else "sym"
    size = "small" if w * h <= 16 else ("medium" if w * h <= 25 else "large")

    d = record.get("descriptors") or {}
    length = d.get("strong_mean_length")
    try:
        length = float(length)
    except (TypeError, ValueError):
        length_bucket = "len=?"
    else:
        length_bucket = "short" if length < 8 else ("medium" if length < 16 else "long")

    criteria = record.get("criteria") or {}
    draw = ((criteria.get("balance") or {}).get("draw_rate"))
    if draw is None:
        draw = ((criteria.get("decisiveness") or {}).get("draw_rate"))
    try:
        draw = float(draw)
    except (TypeError, ValueError):
        draw_bucket = "draw=?"
    else:
        draw_bucket = "lowdraw" if draw < 0.15 else ("middraw" if draw < 0.5 else "highdraw")

    topology = str(board.get("topology", "square") or "square")
    topo_bit = "" if topology == "square" else f"{topology}|"
    return (
        f"{topo_bit}{size}|{win_type}{k}|{mode}|{has_movement}|cap={capture}|init={initial}|"
        f"{misere}|{pie}|{asymmetric}|{length_bucket}|{draw_bucket}"
    )


def behavior_key(record: dict[str, Any]) -> str:
    """Finer observed-play bin: live/dead rules, tension and state variety."""
    d = record.get("descriptors") or {}
    criteria = record.get("criteria") or {}
    usage = d.get("rule_usage") or {}
    dead = tuple(sorted(usage.get("dead") or ()))
    dead_bucket = "live" if not dead else "dead:" + ",".join(dead)
    ten = (criteria.get("tension") or {}).get("score")
    try:
        ten = float(ten)
    except (TypeError, ValueError):
        ten_bucket = "ten=?"
    else:
        ten_bucket = "lowten" if ten < 0.35 else ("midten" if ten < 0.6 else "highten")
    div = (criteria.get("diversity") or {}).get("unique_state_ratio")
    try:
        div = float(div)
    except (TypeError, ValueError):
        div_bucket = "var=?"
    else:
        div_bucket = "rep" if div < 0.6 else ("mixed" if div < 0.9 else "rich")
    complexity = (d.get("complexity") or {}).get("label")
    cx_bucket = f"cx={complexity}" if complexity else "cx=?"
    prog = record.get("program") or {}
    trigger_ids = sorted(
        str(t.get("id")) for t in prog.get("triggers", []) if isinstance(t, dict)
    )
    prims: set[str] = set()
    for key in ("objectives", "legality", "scoring"):
        for entry in prog.get(key, []) or []:
            for field in ("when", "value"):
                if isinstance(entry, dict) and entry.get(field) is not None:
                    prims |= primitive_names(entry[field])
    module_sig = (
        "mods=" + (",".join(trigger_ids) or "none") + ";ops=" + (",".join(sorted(prims)) or "none")
        if prog
        else "mods=?"
    )
    b = d.get("behavior") or {}
    branch_mean = ((b.get("branching") or {}).get("mean"))
    if branch_mean is None:
        branch_mean = (d.get("random") or {}).get("mean_branching")
    try:
        branch_mean = float(branch_mean)
        branch_bucket = "br=low" if branch_mean < 3 else ("br=mid" if branch_mean < 8 else "br=high")
    except (TypeError, ValueError):
        branch_bucket = "br=?"
    mix = b.get("action_mix") or {}
    if mix:
        place_f = float(mix.get("place", 0.0))
        move_f = float(mix.get("move", 0.0))
        pass_f = float(mix.get("pass", 0.0))
        if pass_f > 0.1:
            mix_bucket = "mix=pass"
        elif place_f >= 0.65:
            mix_bucket = "mix=place"
        elif move_f >= 0.65:
            mix_bucket = "mix=move"
        elif place_f > 0.1 and move_f > 0.1:
            mix_bucket = "mix=mixed"
        else:
            mix_bucket = "mix=other"
    else:
        mode = (prog.get("setup") or {}).get("mode", "place") if prog else "place"
        mix_bucket = "mix=move" if mode in ("move", "pieces") else ("mix=place" if mode in ("place", "go") else "mix=mixed")
    cap_rate = b.get("capture_rate")
    if cap_rate is None:
        counts = ((d.get("rule_usage") or {}).get("exercised_counts") or {})
        cap_rate = float(counts.get("capture", 0) or 0) / max(1, int(b.get("games", 0) or 0))
    try:
        cap_rate = float(cap_rate)
        cap_bucket = "cap=none" if cap_rate <= 1e-9 else ("cap=low" if cap_rate < 0.5 else "cap=high")
    except (TypeError, ValueError):
        cap_bucket = "cap=?"
    come = ((b.get("tension") or {}).get("comeback_rate"))
    try:
        come = float(come)
        swing_bucket = "swing=low" if come < 0.15 else "swing=high"
    except (TypeError, ValueError):
        swing_bucket = "swing=?"
    sv = b.get("search") or d.get("search_verification") or {}
    if sv:
        sv_skill = ((sv.get("skill") or {}).get("band_score", sv.get("skill_band")))
        try:
            sv_skill = float(sv_skill)
            search_bucket = "srch=low" if sv_skill < 0.35 else ("srch=mid" if sv_skill < 0.7 else "srch=high")
        except (TypeError, ValueError):
            search_bucket = "srch=on"
    else:
        search_bucket = "srch=off"
    mech_events = b.get("mechanic_events") or {}
    if mech_events:
        if float(mech_events.get("promotion", 0.0) or 0.0) > 0.0:
            mech_bucket = "mech=promotion"
        elif float(mech_events.get("goal", 0.0) or 0.0) > 0.0:
            mech_bucket = "mech=goal"
        else:
            mech_bucket = "mech=base"
    else:
        mech_bucket = "mech=base"
    return (
        f"{dead_bucket}|{ten_bucket}|{div_bucket}|{cx_bucket}|{branch_bucket}|"
        f"{mix_bucket}|{cap_bucket}|{swing_bucket}|{search_bucket}|{mech_bucket}|{module_sig}"
    )


def archive_key(record: dict[str, Any]) -> str:
    """Full bin key (coarse descriptor plus finer behavioural signature)."""
    return f"{descriptor(record)}#{behavior_key(record)}"


def criteria_vector(record: dict[str, Any]) -> tuple[float, ...]:
    c = record.get("criteria") or {}
    vec: list[float] = []
    for name in CRITERIA_ORDER:
        entry = c.get(name) or {}
        val = entry.get("score")
        if val is None and name == "skill":
            val = entry.get("band_score")
        try:
            vec.append(float(val))
        except (TypeError, ValueError):
            vec.append(0.0)
    return tuple(vec)


def pareto_front(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated records over the criteria vector."""
    valid = [r for r in records if r.get("valid")]
    vectors = [(r, criteria_vector(r)) for r in valid]
    front: list[dict[str, Any]] = []
    for i, (ri, vi) in enumerate(vectors):
        dominated = False
        for j, (_rj, vj) in enumerate(vectors):
            if i == j:
                continue
            if all(b >= a for a, b in zip(vi, vj)) and any(b > a for a, b in zip(vi, vj)):
                dominated = True
                break
        if not dominated:
            front.append(ri)
    front.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    return front


_MODE_VALUES = ("place", "move", "both", "place_then_move", "pieces", "go")
_WIN_VALUES = ("line", "group", "majority", "connect", "expr", "royal", "area", "goal")
_CAPTURE_VALUES = ("none", "replacement", "custodian", "flip")
_INITIAL_VALUES = ("none", "corners", "checker", "pieces")


def _one_hot(value: Any, choices: tuple[str, ...]) -> list[float]:
    sval = str(value)
    return [1.0 if sval == c else 0.0 for c in choices]


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def behavior_vector(record: dict[str, Any]) -> tuple[float, ...]:
    """Fixed-length normalized feature vector for behavioral novelty distance."""
    prog = record.get("program") or {}
    board = prog.get("board") or {}
    setup = prog.get("setup") or {}
    players = prog.get("players") or []
    s0 = players[0] if players else {}
    s1 = players[1] if len(players) > 1 else s0
    d = record.get("descriptors") or {}
    b = d.get("behavior") or {}
    criteria = record.get("criteria") or {}
    w = float(board.get("width", 3) or 3)
    h = float(board.get("height", 3) or 3)
    n = max(1.0, w * h)
    max_turns = float(setup.get("max_turns", max(1.0, 2.0 * n)) or max(1.0, 2.0 * n))
    lengths = b.get("length") or {}
    mean_len = lengths.get("mean", d.get("strong_mean_length", 0.0))
    len_norm = _clamp01(float(mean_len or 0.0) / max(1.0, max_turns))
    length_std = _clamp01(float(lengths.get("std", 0.0) or 0.0) / max(1.0, max_turns))
    branching = b.get("branching") or {}
    mean_branch = float(branching.get("mean", (d.get("random") or {}).get("mean_branching", 0.0)) or 0.0)
    branch_norm = _clamp01(mean_branch / max(1.0, 2.0 * n))
    outcomes = b.get("outcomes") or {}
    draw_rate = outcomes.get(
        "draw_rate",
        (criteria.get("balance") or {}).get(
            "draw_rate", (criteria.get("decisiveness") or {}).get("draw_rate", 0.0)
        ),
    )
    seat_imbalance = abs(
        float(outcomes.get("p0_win_rate", 0.5) or 0.0)
        - float(outcomes.get("p1_win_rate", 0.5) or 0.0)
    )
    action_mix = b.get("action_mix") or {}
    place_f = _clamp01(action_mix.get("place", 0.0))
    move_f = _clamp01(action_mix.get("move", 0.0))
    swap_f = _clamp01(action_mix.get("swap", 0.0))
    pass_f = _clamp01(action_mix.get("pass", 0.0))
    capture_rate = _clamp01(b.get("capture_rate", 0.0))
    state = b.get("state") or {}
    unique_state = _clamp01(
        state.get("unique_state_ratio",
                  (criteria.get("diversity") or {}).get("unique_state_ratio", 0.0))
    )
    opening_div = _clamp01(
        state.get("opening_diversity",
                  (criteria.get("diversity") or {}).get("opening_diversity", 0.0))
    )
    tension = b.get("tension") or {}
    lead_changes = _clamp01(float(tension.get("lead_changes", 0.0) or 0.0) / 4.0)
    comeback = _clamp01(tension.get("comeback_rate", 0.0))
    early_decided = _clamp01(tension.get("early_decided_rate", 0.0))
    late_swing = _clamp01(tension.get("late_swing_rate", 0.0))
    rules = b.get("rules") or {}
    live_fraction = _clamp01(rules.get("live_fraction", 1.0))
    exercised_fraction = _clamp01(rules.get("exercised_fraction", 1.0))
    trigger_fire = _clamp01(rules.get("trigger_fire_rate", 1.0))
    complexity = _clamp01(
        float(rules.get("complexity_score", (d.get("complexity") or {}).get("score", 1.0)) or 0.0)
        / 12.0
    )
    mech_events = b.get("mechanic_events") or {}
    promo_rate = _clamp01(mech_events.get("promotion", 0.0))
    displacement_rate = _clamp01(mech_events.get("displacement", 0.0))
    resource_rate = _clamp01(mech_events.get("resources", 0.0))
    goal_rate = _clamp01(mech_events.get("goal", 0.0))
    territory_rate = _clamp01(mech_events.get("territory", 0.0))
    sv = b.get("search") or d.get("search_verification") or {}
    search_skill = _clamp01(
        (sv.get("skill") or {}).get("band_score", sv.get("skill_band", 0.0))
    )
    search_lift = _clamp01(
        (sv.get("lift") or {}).get("search_win_rate", sv.get("search_win_rate", 0.0))
    )
    decision_change = _clamp01(sv.get("decision_change_rate", 0.0))
    search_entropy = _clamp01(
        (sv.get("opening") or {}).get("mcts_entropy", sv.get("opening_entropy", 0.0))
    )
    nums = [
        _clamp01(w / 8.0),
        _clamp01(h / 8.0),
        _clamp01(len(board.get("blocked") or []) / n),
        _clamp01(len(setup.get("pieces") or []) / 8.0),
        1.0 if s0 != s1 else 0.0,
        complexity,
        len_norm,
        length_std,
        branch_norm,
        _clamp01(draw_rate),
        seat_imbalance,
        place_f,
        move_f,
        swap_f,
        pass_f,
        capture_rate,
        unique_state,
        opening_div,
        lead_changes,
        comeback,
        early_decided,
        late_swing,
        live_fraction,
        exercised_fraction,
        trigger_fire,
        search_skill,
        search_lift,
        decision_change,
        search_entropy,
        promo_rate,
        displacement_rate,
        resource_rate,
        goal_rate,
        territory_rate,
    ]
    cats: list[float] = []
    cats.extend(_one_hot(setup.get("mode", "place"), _MODE_VALUES))
    cats.extend(_one_hot(s0.get("win_type", "line"), _WIN_VALUES))
    cap = s0.get("capture") or "none"
    cats.extend(_one_hot(cap, _CAPTURE_VALUES))
    initial = "pieces" if (setup.get("pieces") or setup.get("initial_pieces")) else setup.get("initial", "none")
    cats.extend(_one_hot(initial, _INITIAL_VALUES))
    return tuple(float(x) for x in (nums + cats))


def novelty_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Normalized Euclidean distance in [0, 1] between two behavior vectors."""
    if not a or not b or len(a) != len(b):
        return 1.0
    sq = sum((x - y) * (x - y) for x, y in zip(a, b))
    return max(0.0, min(1.0, math.sqrt(sq / len(a))))


class Archive:
    """Best full evaluation per behavioural bin plus Pareto front and top list."""

    def __init__(self, top_n: int = 20, history: list[dict[str, Any]] | None = None):
        self.top_n = top_n
        self.bins: dict[str, dict[str, Any]] = {}
        self.top: list[dict[str, Any]] = []
        self.front: list[dict[str, Any]] = []
        self._vectors: dict[str, tuple[float, ...]] = {}
        for rec in history or []:
            self.observe(rec)

    def observe(self, record: dict[str, Any]) -> None:
        """Track the behavior vector of any valid evaluated program for novelty."""
        if not record.get("valid"):
            return
        h = str(record.get("program_hash") or "")
        if not h or h in self._vectors:
            return
        self._vectors[h] = behavior_vector(record)

    def novelty(self, record: dict[str, Any], k: int = 5) -> float:
        """Mean distance to the k nearest previously observed programs."""
        vec = behavior_vector(record)
        h = str(record.get("program_hash") or "")
        dists = [
            novelty_distance(vec, other)
            for other_h, other in self._vectors.items()
            if not (h and other_h == h)
        ]
        if not dists:
            return 1.0
        dists.sort()
        kk = max(1, min(int(k), len(dists)))
        return float(sum(dists[:kk]) / kk)

    def add(self, record: dict[str, Any]) -> bool:
        """Add a full record; returns True if it became a bin incumbent."""
        if not record.get("valid"):
            return False
        self.observe(record)
        key = archive_key(record)
        cur = self.bins.get(key)
        if cur is not None and cur.get("score", 0.0) >= record.get("score", 0.0):
            return False
        self.bins[key] = record
        by_hash = {r["program_hash"]: r for r in self.bins.values()}
        entries = list(by_hash.values())
        self.top = sorted(entries, key=lambda r: r.get("score", 0.0), reverse=True)[: self.top_n]
        self.front = pareto_front(entries)
        return True

    def remove(self, program_hash: str) -> bool:
        """Remove a program from the archive bins (used when confirmation fails)."""
        target = str(program_hash or "")
        removed = False
        for key, rec in list(self.bins.items()):
            if str(rec.get("program_hash") or "") == target:
                del self.bins[key]
                removed = True
        if removed:
            by_hash = {r["program_hash"]: r for r in self.bins.values()}
            entries = list(by_hash.values())
            self.top = sorted(
                entries, key=lambda r: r.get("score", 0.0), reverse=True
            )[: self.top_n]
            self.front = pareto_front(entries)
        return removed

    def entries(self) -> list[dict[str, Any]]:
        """All bin incumbents (not just the global top list)."""
        return sorted(self.bins.values(), key=lambda r: r.get("score", 0.0), reverse=True)

    def front_entries(self) -> list[dict[str, Any]]:
        """Pareto-front incumbents across the six criteria."""
        return list(self.front)

    def __len__(self) -> int:
        return len(self.bins)
