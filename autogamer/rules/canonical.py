"""Canonical form under board symmetries.

Two rulesets that differ only by a rotation, reflection or transposition describe
the same game.  ``canonical_key`` picks the lexicographically smallest serialized
form across all eight dihedral transforms; ``ruleset_hash`` hashes that key.
Color relabeling is already implicit because every rule in the grammar treats
both players symmetrically, and the initial patterns are invariant under
symmetry up to relabeling.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from .schema import DIRECTIONS, Ruleset, normalize, ruleset_from_dict, ruleset_to_dict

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


# (name, coordinate fn, vector fn)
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


def _transform(rs: Ruleset, coord_fn, vec_fn) -> Ruleset:
    w, h = rs.width, rs.height
    coords = [coord_fn(c % w, c // w, w, h) for c in rs.blocked]
    new_w = coords[0][2] if coords else _dims(rs, coord_fn)[0]
    new_h = coords[0][3] if coords else _dims(rs, coord_fn)[1]
    blocked = tuple(sorted(y * new_w + x for x, y, _, _ in coords))
    dirs = []
    for d in rs.directions:
        dx, dy = _VECTORS[d]
        ndx, ndy = vec_fn(dx, dy)
        dirs.append(_name_vector(ndx, ndy))
    return normalize(
        Ruleset(
            width=new_w,
            height=new_h,
            blocked=blocked,
            win_type=rs.win_type,
            k=rs.k,
            directions=tuple(sorted(set(dirs))),
            group_diagonal=rs.group_diagonal,
            misere=rs.misere,
            placement=rs.placement,
            movement=rs.movement,
            capture=rs.capture,
            mode=rs.mode,
            pie_rule=rs.pie_rule,
            initial=rs.initial,
            max_turns=rs.max_turns,
        )
    )


def _dims(rs: Ruleset, coord_fn) -> tuple[int, int]:
    # A corner and the center-ish point suffice to recover the new dimensions.
    _, _, nw, nh = coord_fn(0, 0, rs.width, rs.height)
    return nw, nh


def all_symmetries(rs: Ruleset) -> list[Ruleset]:
    rs = normalize(rs)
    return [rs] + [_transform(rs, c, v) for _, c, v in _TRANSFORMS[1:]]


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
    "ruleset_from_dict",
]
