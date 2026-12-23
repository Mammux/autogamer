"""The ruleset record and its normal form.

A ruleset describes a symmetric two-player board game.  Rules are intentionally
compositional so that mutations can add, remove or tweak one module at a time:

* board geometry: rectangular grid with optional blocked cells
* objective: line, connected group or majority; optionally misere
* action repertoire: placement, movement, or both, plus an optional swap/pie rule
* capture: replacement, custodial removal or sandwich flipping
* setup and termination: initial pattern and a ply limit

Cells are indexed row-major (y * width + x) with y = 0 at the top row.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

MIN_SIZE = 3
MAX_SIZE = 6
MAX_CELLS = 36

DIRECTIONS = ("h", "v", "d1", "d2")
WIN_TYPES = ("line", "group", "majority")
PLACEMENTS = ("any", "adjacent_own", "adjacent_stones", "gravity")
MOVEMENTS = ("step", "king", "slide", "queen", "any")
CAPTURES = ("replacement", "custodian", "flip")
MODES = ("place", "move", "both", "place_then_move")
INITIALS = ("none", "corners", "checker")


def default_max_turns(width: int, height: int) -> int:
    return 2 * width * height


@dataclass(frozen=True, slots=True)
class Ruleset:
    width: int = 3
    height: int = 3
    blocked: tuple[int, ...] = ()
    win_type: str = "line"
    k: int = 3
    directions: tuple[str, ...] = DIRECTIONS
    group_diagonal: bool = False
    misere: bool = False
    placement: str | None = "any"
    movement: str | None = None
    capture: str | None = None
    mode: str = "place"
    pie_rule: bool = False
    initial: str = "none"
    max_turns: int = 18

    @property
    def n_cells(self) -> int:
        return self.width * self.height

    def __str__(self) -> str:
        return summary(self)


def normalize(rs: Ruleset) -> Ruleset:
    """Canonicalize irrelevant fields and sort collections."""
    blocked = tuple(sorted(set(rs.blocked)))
    win_type = rs.win_type
    k = rs.k
    directions = rs.directions
    group_diagonal = rs.group_diagonal
    if win_type == "majority":
        k = 0
        directions = ()
        group_diagonal = False
    elif win_type == "group":
        directions = ()
    elif win_type == "line":
        directions = tuple(sorted(set(directions)))
        group_diagonal = False

    placement = rs.placement
    movement = rs.movement
    initial = rs.initial
    if rs.mode == "place":
        movement = None
        initial = "none"
    elif rs.mode == "move":
        placement = None

    return replace(
        rs,
        blocked=blocked,
        directions=directions,
        group_diagonal=bool(group_diagonal),
        placement=placement,
        movement=movement,
        initial=initial,
    )


def ruleset_to_dict(rs: Ruleset) -> dict[str, Any]:
    rs = normalize(rs)
    d: dict[str, Any] = {
        "width": rs.width,
        "height": rs.height,
        "blocked": list(rs.blocked),
        "win_type": rs.win_type,
        "k": rs.k,
        "directions": list(rs.directions),
        "group_diagonal": rs.group_diagonal,
        "misere": rs.misere,
        "placement": rs.placement,
        "movement": rs.movement,
        "capture": rs.capture,
        "mode": rs.mode,
        "pie_rule": rs.pie_rule,
        "initial": rs.initial,
        "max_turns": rs.max_turns,
    }
    return d


def ruleset_from_dict(d: dict[str, Any]) -> Ruleset:
    known = {
        "width",
        "height",
        "blocked",
        "win_type",
        "k",
        "directions",
        "group_diagonal",
        "misere",
        "placement",
        "movement",
        "capture",
        "mode",
        "pie_rule",
        "initial",
        "max_turns",
    }
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown ruleset fields: {sorted(unknown)}")
    rs = Ruleset(
        width=int(d.get("width", 3)),
        height=int(d.get("height", 3)),
        blocked=tuple(int(c) for c in d.get("blocked", ())),
        win_type=str(d.get("win_type", "line")),
        k=int(d.get("k", 3)),
        directions=tuple(str(x) for x in d.get("directions", DIRECTIONS)),
        group_diagonal=bool(d.get("group_diagonal", False)),
        misere=bool(d.get("misere", False)),
        placement=d.get("placement", "any"),
        movement=d.get("movement"),
        capture=d.get("capture"),
        mode=str(d.get("mode", "place")),
        pie_rule=bool(d.get("pie_rule", False)),
        initial=str(d.get("initial", "none")),
        max_turns=int(d.get("max_turns", default_max_turns(int(d.get("width", 3)), int(d.get("height", 3))))),
    )
    return normalize(rs)


def action_space_size(n_cells: int) -> int:
    """Global action ids: place (cells), move (src * N + dst), swap (last)."""
    return n_cells + n_cells * n_cells + 1


def summary(rs: Ruleset) -> str:
    rs = normalize(rs)
    bits = [f"{rs.width}x{rs.height}"]
    if rs.blocked:
        bits.append(f"{len(rs.blocked)} blocked")
    if rs.win_type == "line":
        bits.append(f"{rs.k}-in-row[{'/'.join(rs.directions)}]")
    elif rs.win_type == "group":
        bits.append(f"group>={rs.k}{'(8)' if rs.group_diagonal else '(4)'}")
    else:
        bits.append("majority")
    if rs.misere:
        bits.append("misere")
    bits.append(f"mode={rs.mode}")
    if rs.placement:
        bits.append(f"place={rs.placement}")
    if rs.movement:
        bits.append(f"move={rs.movement}")
    if rs.capture:
        bits.append(f"capture={rs.capture}")
    if rs.initial != "none":
        bits.append(f"initial={rs.initial}")
    if rs.pie_rule:
        bits.append("pie")
    bits.append(f"max_turns={rs.max_turns}")
    return " ".join(bits)
