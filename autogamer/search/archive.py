"""Quality-diversity archive of full evaluations.

Bins combine structural family descriptors with coarse behavioural descriptors
(strong-play game length and draw rate), plus a finer behavioural signature
(utilization pattern, tension bucket and state diversity) so the search keeps
incumbents from several styles of game instead of only the highest-scoring
family.  The archive also tracks the Pareto front over the six evaluation
criteria so parent selection can draw from different trade-off fronts.
"""

from __future__ import annotations

from typing import Any

from autogamer.rules.expr import primitive_names

CRITERIA_ORDER = ("depth", "skill", "balance", "decisiveness", "tension", "diversity")


def descriptor(record: dict[str, Any]) -> str:
    """Coarse structural/behavioural descriptor used as a quality-diversity bin."""
    prog = record.get("program")
    if isinstance(prog, dict) and prog.get("board"):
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
    else:
        rs = record.get("ruleset", record)
        w, h = int(rs.get("width", 3)), int(rs.get("height", 3))
        win_type = rs.get("win_type", "line")
        k = rs.get("k", 0) if win_type != "majority" else "maj"
        mode = rs.get("mode", "place")
        has_movement = "no" if mode == "place" else "yes"
        capture = rs.get("capture") or "none"
        initial = rs.get("initial", "none")
        misere = "misere" if rs.get("misere") else "normal"
        pie = "pie" if rs.get("pie_rule") else "nopie"
        asymmetric = "asym" if (
            rs.get("p0_rules") is not None and rs.get("p1_rules") is not None
        ) else "sym"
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

    return (
        f"{size}|{win_type}{k}|{mode}|{has_movement}|cap={capture}|init={initial}|"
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
    return f"{dead_bucket}|{ten_bucket}|{div_bucket}|{cx_bucket}|{module_sig}"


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


class Archive:
    """Best full evaluation per behavioural bin plus Pareto front and top list."""

    def __init__(self, top_n: int = 20):
        self.top_n = top_n
        self.bins: dict[str, dict[str, Any]] = {}
        self.top: list[dict[str, Any]] = []
        self.front: list[dict[str, Any]] = []

    def add(self, record: dict[str, Any]) -> bool:
        """Add a full record; returns True if it became a bin incumbent."""
        if not record.get("valid"):
            return False
        key = archive_key(record)
        cur = self.bins.get(key)
        if cur is not None and cur.get("score", 0.0) >= record.get("score", 0.0):
            return False
        self.bins[key] = record
        by_hash = {r["ruleset_hash"]: r for r in self.bins.values()}
        entries = list(by_hash.values())
        self.top = sorted(entries, key=lambda r: r.get("score", 0.0), reverse=True)[: self.top_n]
        self.front = pareto_front(entries)
        return True

    def entries(self) -> list[dict[str, Any]]:
        """All bin incumbents (not just the global top list)."""
        return sorted(self.bins.values(), key=lambda r: r.get("score", 0.0), reverse=True)

    def front_entries(self) -> list[dict[str, Any]]:
        """Pareto-front incumbents across the six criteria."""
        return list(self.front)

    def __len__(self) -> int:
        return len(self.bins)
