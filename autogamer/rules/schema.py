"""The ruleset record and its normal form.

A ruleset describes a two-player board game.  Rules are intentionally
compositional so that mutations can add, remove or tweak one module at a time:

* board geometry: rectangular grid with optional blocked cells
* objective: line, connected group or majority; optionally misere
* action repertoire: placement, movement, or both, plus an optional swap/pie rule
* capture: replacement, custodial removal or sandwich flipping
* setup and termination: initial pattern and a ply limit

By default both players share the same rules.  A ruleset can optionally give the
two players separate :class:`PlayerRules` (objective, placement, movement and
capture), e.g. X needing four in a row while O needs five.  Asymmetric rulesets
store both full specs in ``p0_rules`` / ``p1_rules``; symmetric rulesets omit
them from serialization, keeping their representation unchanged.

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
class PlayerRules:
    win_type: str = "line"
    k: int = 3
    directions: tuple[str, ...] = DIRECTIONS
    group_diagonal: bool = False
    misere: bool = False
    placement: str | None = "any"
    movement: str | None = None
    capture: str | None = None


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
    p0_rules: PlayerRules | None = None
    p1_rules: PlayerRules | None = None

    @property
    def n_cells(self) -> int:
        return self.width * self.height

    def __str__(self) -> str:
        return summary(self)


def player_rules_to_dict(spec: PlayerRules) -> dict[str, Any]:
    return {
        "win_type": spec.win_type,
        "k": spec.k,
        "directions": list(spec.directions),
        "group_diagonal": spec.group_diagonal,
        "misere": spec.misere,
        "placement": spec.placement,
        "movement": spec.movement,
        "capture": spec.capture,
    }


def player_rules_from_dict(d: dict[str, Any]) -> PlayerRules:
    allowed = {
        "win_type",
        "k",
        "directions",
        "group_diagonal",
        "misere",
        "placement",
        "movement",
        "capture",
    }
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown player rules fields: {sorted(unknown)}")
    return PlayerRules(
        win_type=str(d.get("win_type", "line")),
        k=int(d.get("k", 3)),
        directions=tuple(str(x) for x in d.get("directions", DIRECTIONS)),
        group_diagonal=bool(d.get("group_diagonal", False)),
        misere=bool(d.get("misere", False)),
        placement=d.get("placement", "any"),
        movement=d.get("movement"),
        capture=d.get("capture"),
    )


def _shared_spec(rs: Ruleset) -> PlayerRules:
    return PlayerRules(
        win_type=rs.win_type,
        k=rs.k,
        directions=rs.directions,
        group_diagonal=rs.group_diagonal,
        misere=rs.misere,
        placement=rs.placement,
        movement=rs.movement,
        capture=rs.capture,
    )


def effective_player_rules(rs: Ruleset, player: int) -> PlayerRules:
    """Resolve the rules used by ``player`` (0 = X, 1 = O)."""
    if rs.p0_rules is None and rs.p1_rules is None:
        return _shared_spec(rs)
    spec = rs.p0_rules if player == 0 else rs.p1_rules
    return spec if spec is not None else _shared_spec(rs)


def is_asymmetric(rs: Ruleset) -> bool:
    rs = normalize(rs)
    return rs.p0_rules is not None and rs.p1_rules is not None and rs.p0_rules != rs.p1_rules


def _normalize_spec(spec: PlayerRules, mode: str) -> PlayerRules:
    win_type = spec.win_type
    k = spec.k
    directions = spec.directions
    group_diagonal = spec.group_diagonal
    if win_type == "majority":
        k = 0
        directions = ()
        group_diagonal = False
    elif win_type == "group":
        directions = ()
    elif win_type == "line":
        directions = tuple(sorted(set(directions)))
        group_diagonal = False
    placement = spec.placement
    movement = spec.movement
    if mode == "place":
        movement = None
    elif mode == "move":
        placement = None
    return replace(
        spec,
        k=k,
        directions=directions,
        group_diagonal=bool(group_diagonal),
        placement=placement,
        movement=movement,
    )


def normalize(rs: Ruleset) -> Ruleset:
    """Canonicalize irrelevant fields and sort collections."""
    blocked = tuple(sorted(set(rs.blocked)))
    initial = rs.initial
    if rs.mode == "place":
        initial = "none"
    spec0 = _normalize_spec(effective_player_rules(rs, 0), rs.mode)
    spec1 = _normalize_spec(effective_player_rules(rs, 1), rs.mode)
    asymmetric = spec0 != spec1
    p0_rules = spec0 if asymmetric else None
    p1_rules = spec1 if asymmetric else None
    return replace(
        rs,
        blocked=blocked,
        win_type=spec0.win_type,
        k=spec0.k,
        directions=spec0.directions,
        group_diagonal=spec0.group_diagonal,
        misere=spec0.misere,
        placement=spec0.placement,
        movement=spec0.movement,
        capture=spec0.capture,
        initial=initial,
        p0_rules=p0_rules,
        p1_rules=p1_rules,
    )


def with_player_rules(rs: Ruleset, spec0: PlayerRules, spec1: PlayerRules) -> Ruleset:
    """Return a normalized ruleset whose players use ``spec0`` and ``spec1``."""
    return normalize(
        replace(
            rs,
            win_type=spec0.win_type,
            k=spec0.k,
            directions=spec0.directions,
            group_diagonal=spec0.group_diagonal,
            misere=spec0.misere,
            placement=spec0.placement,
            movement=spec0.movement,
            capture=spec0.capture,
            p0_rules=spec0,
            p1_rules=spec1,
        )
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
    if rs.p0_rules is not None and rs.p1_rules is not None:
        d["p0_rules"] = player_rules_to_dict(rs.p0_rules)
        d["p1_rules"] = player_rules_to_dict(rs.p1_rules)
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
        "p0_rules",
        "p1_rules",
    }
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown ruleset fields: {sorted(unknown)}")
    p0 = player_rules_from_dict(d["p0_rules"]) if d.get("p0_rules") is not None else None
    p1 = player_rules_from_dict(d["p1_rules"]) if d.get("p1_rules") is not None else None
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
        p0_rules=p0,
        p1_rules=p1,
    )
    return normalize(rs)


def action_space_size(n_cells: int) -> int:
    """Global action ids: place (cells), move (src * N + dst), swap (last)."""
    return n_cells + n_cells * n_cells + 1


def _objective_label(spec: PlayerRules) -> str:
    if spec.win_type == "line":
        text = f"line k={spec.k}[{'/'.join(spec.directions)}]"
    elif spec.win_type == "group":
        text = f"group>={spec.k}{'(8)' if spec.group_diagonal else '(4)'}"
    else:
        text = "majority"
    if spec.misere:
        text += " misere"
    return text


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
    if rs.p0_rules is not None and rs.p1_rules is not None and rs.p0_rules != rs.p1_rules:
        diffs = []
        if _objective_label(rs.p0_rules) != _objective_label(rs.p1_rules):
            diffs.append(f"goal X={_objective_label(rs.p0_rules)} O={_objective_label(rs.p1_rules)}")
        for field in ("placement", "movement", "capture"):
            a, b = getattr(rs.p0_rules, field), getattr(rs.p1_rules, field)
            if a != b:
                diffs.append(f"{field} X={a or 'none'} O={b or 'none'}")
        bits.append("asym: " + "; ".join(diffs))
    return " ".join(bits)
