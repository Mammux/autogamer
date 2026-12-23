"""Quality-diversity archive of full evaluations."""

from __future__ import annotations

from typing import Any


def descriptor(record: dict[str, Any]) -> str:
    """Coarse descriptor used as a quality-diversity bin."""
    rs = record.get("ruleset", record)
    w, h = int(rs.get("width", 3)), int(rs.get("height", 3))
    size = "small" if w * h <= 16 else ("medium" if w * h <= 25 else "large")
    win_type = rs.get("win_type", "line")
    k = rs.get("k", 0) if win_type != "majority" else "maj"
    mode = rs.get("mode", "place")
    has_movement = "no" if mode == "place" else "yes"
    capture = rs.get("capture") or "none"
    initial = rs.get("initial", "none")
    misere = "misere" if rs.get("misere") else "normal"
    pie = "pie" if rs.get("pie_rule") else "nopie"
    return f"{size}|{win_type}{k}|{mode}|{has_movement}|cap={capture}|init={initial}|{misere}|{pie}"


class Archive:
    """Best full evaluation per descriptor bin plus a global top list."""

    def __init__(self, top_n: int = 20):
        self.top_n = top_n
        self.bins: dict[str, dict[str, Any]] = {}
        self.top: list[dict[str, Any]] = []

    def add(self, record: dict[str, Any]) -> bool:
        """Add a full record; returns True if it became a bin incumbent."""
        if not record.get("valid"):
            return False
        key = descriptor(record)
        cur = self.bins.get(key)
        if cur is not None and cur.get("score", 0.0) >= record.get("score", 0.0):
            return False
        self.bins[key] = record
        # rebuild top list from bins (unique by hash)
        by_hash = {r["ruleset_hash"]: r for r in self.bins.values()}
        self.top = sorted(by_hash.values(), key=lambda r: r.get("score", 0.0), reverse=True)[: self.top_n]
        return True

    def entries(self) -> list[dict[str, Any]]:
        return list(self.top)

    def __len__(self) -> int:
        return len(self.bins)
