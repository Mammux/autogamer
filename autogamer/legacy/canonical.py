"""Canonical form under board symmetries.

Two rulesets that differ only by a rotation, reflection or transposition describe
the same game, provided the transformation also preserves the labelled initial
setup (X vs O stones), the gravity direction when gravity placement is used, and
the identities of the two players (asymmetric rules are *not* swapped, because
X always moves first).  ``canonical_key`` picks the lexicographically smallest
serialized form across the valid transforms; ``ruleset_hash`` hashes that key.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from autogamer.rules.geometry import initial_bitboards
from .schema import (
    DIRECTIONS,
    PlayerRules,
    Ruleset,
    effective_player_rules,
    normalize,
    ruleset_to_dict,
)

_VECTORS = {"h": (1, 0), "v": (0, 1), "d1": (1, 1), "d2": (1, -1)}


def _name_vector(dx: int, dy: int) -> str:
    if dx == 0 and dy == 0:
        raise ValueError("zero direction vector")
    if dy == 0:
        return "h"
    if dx == 0:
        return "v"
    if dx == dy or dx == -dy:
        return "d1" if dx == dy else "d2"
    raise ValueError(f"unexpected direction vector {(dx, dy)}")


_Transform = tuple[
    str,
    Callable[[int, int, int, int], tuple[int, int, int, int]],
    Callable[[int, int], tuple[int, int]],
]


def _id(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return x, y, w, h


def _rot90(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return h - 1 - y, x, h, w


def _rot180(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return w - 1 - x, h - 1 - y, w, h


def _rot270(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return y, w - 1 - x, h, w


def _mirror_x(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return w - 1 - x, y, w, h


def _mirror_y(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return x, h - 1 - y, w, h


def _transpose(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return y, x, h, w


def _anti_transpose(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return h - 1 - y, w - 1 - x, h, w


_TRANSFORMS: tuple[_Transform, ...] = (
    ("id", _id, lambda dx, dy: (dx, dy)),
    ("rot90", _rot90, lambda dx, dy: (-dy, dx)),
    ("rot180", _rot180, lambda dx, dy: (-dx, -dy)),
    ("rot270", _rot270, lambda dx, dy: (dy, -dx)),
    ("mirror_x", _mirror_x, lambda dx, dy: (-dx, dy)),
    ("mirror_y", _mirror_y, lambda dx, dy: (dx, -dy)),
    ("transpose", _transpose, lambda dx, dy: (dy, dx)),
    ("anti_transpose", _anti_transpose, lambda dx, dy: (-dy, -dx)),
)


def _transform_spec(spec: PlayerRules, vec_fn) -> PlayerRules:
    dirs: list[str] = []
    if spec.win_type == "line":
        for d in spec.directions:
            dx, dy = _VECTORS[d]
            ndx, ndy = vec_fn(dx, dy)
            dirs.append(_name_vector(ndx, ndy))
    return PlayerRules(
        win_type=spec.win_type,
        k=spec.k,
        directions=tuple(sorted(set(dirs))),
        group_diagonal=spec.group_diagonal,
        misere=spec.misere,
        placement=spec.placement,
        movement=spec.movement,
        capture=spec.capture,
        expr=spec.expr,
    )


def _map_bits(bits: int, coord_fn, w: int, h: int, nw: int) -> int:
    out = 0
    while bits:
        lsb = bits & -bits
        c = lsb.bit_length() - 1
        x, y = c % w, c // w
        nx, ny, _, _ = coord_fn(x, y, w, h)
        out |= 1 << (ny * nw + nx)
        bits ^= lsb
    return out


def _transform_candidate(
    rs: Ruleset, spec0: PlayerRules, spec1: PlayerRules, name: str, coord_fn, vec_fn
) -> Ruleset | None:
    w, h = rs.width, rs.height
    # Gravity is always "downwards" in the engine, so only axis-preserving
    # left/right symmetries are valid when gravity placement is in play.
    if (spec0.placement == "gravity" or spec1.placement == "gravity") and name not in (
        "id",
        "mirror_x",
    ):
        return None
    _, _, nw, nh = coord_fn(0, 0, w, h)

    def map_cell(c: int) -> int:
        x, y = c % w, c // w
        nx, ny, _, _ = coord_fn(x, y, w, h)
        return ny * nw + nx

    blocked = tuple(sorted(map_cell(c) for c in rs.blocked))
    ns0 = _transform_spec(spec0, vec_fn)
    ns1 = _transform_spec(spec1, vec_fn)

    # The transformed starting stones must equal the standard starting setup for
    # the transformed board (same player labels, same order).
    p0, p1 = initial_bitboards(rs)
    m0 = _map_bits(p0, coord_fn, w, h, nw)
    m1 = _map_bits(p1, coord_fn, w, h, nw)
    target = Ruleset(width=nw, height=nh, blocked=blocked, mode=rs.mode, initial=rs.initial)
    tp0, tp1 = initial_bitboards(target)
    if (m0, m1) != (tp0, tp1):
        return None

    cand = Ruleset(
        width=nw,
        height=nh,
        blocked=blocked,
        win_type=ns0.win_type,
        k=ns0.k,
        directions=ns0.directions,
        group_diagonal=ns0.group_diagonal,
        misere=ns0.misere,
        placement=ns0.placement,
        movement=ns0.movement,
        capture=ns0.capture,
        mode=rs.mode,
        pie_rule=rs.pie_rule,
        initial=rs.initial,
        max_turns=rs.max_turns,
        p0_rules=ns0,
        p1_rules=ns1,
        royal_check=rs.royal_check,
        expr=ns0.expr,
    )
    return normalize(cand)


def all_symmetries(rs: Ruleset) -> list[Ruleset]:
    rs = normalize(rs)
    # Piece rulesets carry an explicit initial layout and relative piece
    # directions; keep their orientation so the starting position is displayed
    # as authored and legacy-style symmetry dedupe is not applied.  Go boards
    # are likewise kept in their authored orientation.
    if rs.mode in ("pieces", "go"):
        return [rs]
    spec0 = effective_player_rules(rs, 0)
    spec1 = effective_player_rules(rs, 1)
    # Generic expressions are opaque to board symmetry transforms; keep their
    # authored orientation rather than transforming only half of the program.
    if spec0.win_type == "expr" or spec1.win_type == "expr":
        return [rs]
    out: list[Ruleset] = []
    connect = spec0.win_type == "connect" or spec1.win_type == "connect"
    for name, coord_fn, vec_fn in _TRANSFORMS:
        # Connection games tie X to top-bottom and O to left-right, so only
        # transforms that preserve those axes leave the game unchanged.
        if connect and name not in ("id", "rot180", "mirror_x", "mirror_y"):
            continue
        cand = _transform_candidate(rs, spec0, spec1, name, coord_fn, vec_fn)
        if cand is not None:
            out.append(cand)
    return out


def canonical_ruleset(rs: Ruleset) -> Ruleset:
    candidates = all_symmetries(rs)
    keyed: list[tuple[str, Ruleset]] = []
    for cand in candidates:
        d: dict[str, Any] = ruleset_to_dict(cand)
        key = json.dumps(d, sort_keys=True, separators=(",", ":"))
        keyed.append((key, cand))
    keyed.sort(key=lambda kv: kv[0])
    return keyed[0][1]


def canonical_key(rs: Ruleset) -> str:
    d = ruleset_to_dict(canonical_ruleset(rs))
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def ruleset_hash(rs: Ruleset) -> str:
    return hashlib.sha256(canonical_key(rs).encode("utf-8")).hexdigest()[:12]


__all__ = [
    "all_symmetries",
    "canonical_key",
    "canonical_ruleset",
    "ruleset_hash",
]
