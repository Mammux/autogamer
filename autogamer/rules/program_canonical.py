"""Program-native canonicalization under board symmetries."""

from __future__ import annotations

import json
from typing import Any

from . import geometry
from .program import canonical_program, program_json
from .program_modules import sync_program_modules

_VECTORS = {"h": (1, 0), "v": (0, 1), "d1": (1, 1), "d2": (1, -1)}


def _id(x: int, y: int, w: int, h: int):
    return x, y, w, h


def _rot90(x: int, y: int, w: int, h: int):
    return h - 1 - y, x, h, w


def _rot180(x: int, y: int, w: int, h: int):
    return w - 1 - x, h - 1 - y, w, h


def _rot270(x: int, y: int, w: int, h: int):
    return y, w - 1 - x, h, w


def _mirror_x(x: int, y: int, w: int, h: int):
    return w - 1 - x, y, w, h


def _mirror_y(x: int, y: int, w: int, h: int):
    return x, h - 1 - y, w, h


def _transpose(x: int, y: int, w: int, h: int):
    return y, x, h, w


def _anti_transpose(x: int, y: int, w: int, h: int):
    return h - 1 - y, w - 1 - x, h, w


_TRANSFORMS = (
    ("id", _id, lambda dx, dy: (dx, dy)),
    ("rot90", _rot90, lambda dx, dy: (-dy, dx)),
    ("rot180", _rot180, lambda dx, dy: (-dx, -dy)),
    ("rot270", _rot270, lambda dx, dy: (dy, -dx)),
    ("mirror_x", _mirror_x, lambda dx, dy: (-dx, dy)),
    ("mirror_y", _mirror_y, lambda dx, dy: (dx, -dy)),
    ("transpose", _transpose, lambda dx, dy: (dy, dx)),
    ("anti_transpose", _anti_transpose, lambda dx, dy: (-dy, -dx)),
)


def _name_vector(dx: int, dy: int) -> str:
    if dy == 0:
        return "h"
    if dx == 0:
        return "v"
    if dx == dy:
        return "d1"
    if dx == -dy:
        return "d2"
    raise ValueError("bad vector")


def _initial_bits(w: int, h: int, blocked: set[int], initial: str) -> tuple[int, int]:
    p0 = p1 = 0
    if initial == "corners":
        p0 |= 1 << 0
        p1 |= 1 << (w * h - 1)
    elif initial == "checker":
        for c in range(w * h):
            if c in blocked:
                continue
            x, y = c % w, c // w
            if (x + y) % 2 == 0:
                p0 |= 1 << c
            else:
                p1 |= 1 << c
    return p0, p1


def _map_bits(bits: int, w: int, h: int, coord_fn, nw: int) -> int:
    out = 0
    while bits:
        lsb = bits & -bits
        c = lsb.bit_length() - 1
        x, y = c % w, c // w
        nx, ny, _, _ = coord_fn(x, y, w, h)
        out |= 1 << (ny * nw + nx)
        bits ^= lsb
    return out


def _base_only(program: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": program.get("schema", "autogamer.rule-ir"),
        "version": program.get("version", 2),
        "board": json.loads(json.dumps(program.get("board") or {})),
        "setup": json.loads(json.dumps(program.get("setup") or {})),
        "players": json.loads(json.dumps(program.get("players") or [])),
    }


def all_program_symmetries(program: dict[str, Any]) -> list[dict[str, Any]]:
    p = canonical_program(program)
    board = p.get("board") or {}
    if str(board.get("topology", "square") or "square") != "square":
        return [p]
    setup = p.get("setup") or {}
    players = p.get("players") or []
    mode = setup.get("mode", "place")
    if mode in ("go", "pieces") or setup.get("pieces"):
        return [p]
    if setup.get("regions") or setup.get("phases"):
        return [p]
    if any(spec.get("win_type") == "expr" for spec in players):
        return [p]
    base = canonical_program(sync_program_modules(_base_only(p)))
    if base != p:
        # custom module edits are opaque to board symmetry transforms
        return [p]
    board = p["board"]
    w, h = int(board["width"]), int(board["height"])
    blocked = set(int(c) for c in board.get("blocked", []))
    initial = str(setup.get("initial", "none"))
    gravity = any(spec.get("placement") == "gravity" for spec in players)
    connect = any(spec.get("win_type") == "connect" for spec in players)
    out: list[dict[str, Any]] = []
    for name, coord_fn, vec_fn in _TRANSFORMS:
        if gravity and name not in ("id", "mirror_x"):
            continue
        if connect and name not in ("id", "rot180", "mirror_x", "mirror_y"):
            continue
        _, _, nw, nh = coord_fn(0, 0, w, h)
        n = nw * nh
        map_cell = lambda c: (
            lambda xy: xy[1] * nw + xy[0]
        )(coord_fn(c % w, c // w, w, h)[:2])
        new_blocked = tuple(sorted(map_cell(c) for c in blocked))
        if 0 <= n and n == 0:
            continue
        # initial setup must be the standard setup for the transformed board
        p0, p1 = _initial_bits(w, h, blocked, initial)
        nblocked = set(new_blocked)
        tp0, tp1 = _initial_bits(nw, nh, nblocked, initial)
        m0 = _map_bits(p0, w, h, coord_fn, nw)
        m1 = _map_bits(p1, w, h, coord_fn, nw)
        if (m0, m1) != (tp0, tp1):
            continue
        new_players = []
        for spec in players:
            ns = dict(spec)
            if ns.get("win_type") == "line":
                dirs = []
                for d in ns.get("directions", []):
                    dx, dy = _VECTORS[d]
                    ndx, ndy = vec_fn(dx, dy)
                    dirs.append(_name_vector(ndx, ndy))
                ns["directions"] = sorted(set(dirs))
            if ns.get("win_type") == "goal":
                ns["goal_cells"] = sorted(
                    map_cell(int(c)) for c in (ns.get("goal_cells") or [])
                )
            new_players.append(ns)
        cand = {
            "schema": p.get("schema", "autogamer.rule-ir"),
            "version": p.get("version", 2),
            "board": {"width": nw, "height": nh, "blocked": list(new_blocked)},
            "setup": dict(setup),
            "players": new_players,
        }
        cand["setup"]["pieces"] = []
        cand["setup"]["initial_pieces"] = []
        cand = canonical_program(sync_program_modules(cand))
        out.append(cand)
    return out or [p]


def canonicalize_program(program: dict[str, Any]) -> dict[str, Any]:
    candidates = all_program_symmetries(program)
    return min(candidates, key=program_json)


__all__ = ["all_program_symmetries", "canonicalize_program"]
