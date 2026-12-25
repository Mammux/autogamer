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

from dataclasses import dataclass, field, replace
from typing import Any

from autogamer.rules.expr import canonical_expr, describe_expr, validate_expr

MIN_SIZE = 3
MAX_SIZE = 8
MAX_CELLS = 64
MAX_CLASSIC_SIZE = 6

DIRECTIONS = ("h", "v", "d1", "d2")
WIN_TYPES = ("line", "group", "majority", "royal", "area", "connect", "expr")
KO_RULES = ("simple", "superko", "none")
PLACEMENTS = ("any", "adjacent_own", "adjacent_stones", "gravity")
MOVEMENTS = ("step", "king", "slide", "queen", "any")
CAPTURES = ("replacement", "custodian", "flip")
MODES = ("place", "move", "both", "place_then_move", "pieces", "go")
INITIALS = ("none", "corners", "checker")
PATTERN_CAPTURES = ("any", "empty", "capture")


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
    expr: dict[str, Any] | None = field(default=None, hash=False, compare=True)


@dataclass(frozen=True, slots=True)
class MovePattern:
    """One movement option of a piece.

    ``steps`` are leaper offsets (e.g. a knight) and ``rays`` are slide
    directions (e.g. a rook/bishop), optionally capped by ``max_range``.
    With ``relative=True`` offsets are given from player 0's forward direction
    (towards decreasing y) and are rotated 180 degrees for player 1.
    ``capture`` restricts the destination: ``any`` (empty or enemy), ``empty``
    (non-capturing only) or ``capture`` (capturing only).
    """

    steps: tuple[tuple[int, int], ...] = ()
    rays: tuple[tuple[int, int], ...] = ()
    max_range: int | None = None
    capture: str = "any"
    relative: bool = False


@dataclass(frozen=True, slots=True)
class PieceDef:
    id: str
    moves: tuple[MovePattern, ...] = ()
    royal: bool = False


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
    pieces: tuple[PieceDef, ...] = ()
    initial_pieces: tuple[tuple[int, int, str], ...] = ()
    repetition_limit: int | None = 3
    # go-mode options (only serialized when mode == "go")
    komi: float = 0.0
    ko_rule: str = "simple"
    allow_suicide: bool = False
    passes_to_end: int = 2
    # piece-mode check/royal-safety option and generic objective expression
    royal_check: bool = False
    expr: dict[str, Any] | None = field(default=None, hash=False, compare=True)

    @property
    def n_cells(self) -> int:
        return self.width * self.height

    def __str__(self) -> str:
        return summary(self)


def player_rules_to_dict(spec: PlayerRules) -> dict[str, Any]:
    out = {
        "win_type": spec.win_type,
        "k": spec.k,
        "directions": list(spec.directions),
        "group_diagonal": spec.group_diagonal,
        "misere": spec.misere,
        "placement": spec.placement,
        "movement": spec.movement,
        "capture": spec.capture,
    }
    if spec.expr is not None:
        out["expr"] = spec.expr
    return out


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
        "expr",
    }
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown player rules fields: {sorted(unknown)}")
    expr = d.get("expr")
    return PlayerRules(
        win_type=str(d.get("win_type", "line")),
        k=int(d.get("k", 3)),
        directions=tuple(str(x) for x in d.get("directions", DIRECTIONS)),
        group_diagonal=bool(d.get("group_diagonal", False)),
        misere=bool(d.get("misere", False)),
        placement=d.get("placement", "any"),
        movement=d.get("movement"),
        capture=d.get("capture"),
        expr=canonical_expr(expr) if expr is not None else None,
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
        expr=rs.expr,
    )


def move_pattern_to_dict(p: MovePattern) -> dict[str, Any]:
    return {
        "steps": [list(s) for s in p.steps],
        "rays": [list(r) for r in p.rays],
        "max_range": p.max_range,
        "capture": p.capture,
        "relative": p.relative,
    }


def move_pattern_from_dict(d: dict[str, Any]) -> MovePattern:
    allowed = {"steps", "rays", "max_range", "capture", "relative"}
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown move pattern fields: {sorted(unknown)}")
    max_range = d.get("max_range")
    return MovePattern(
        steps=tuple((int(s[0]), int(s[1])) for s in d.get("steps", ())),
        rays=tuple((int(r[0]), int(r[1])) for r in d.get("rays", ())),
        max_range=int(max_range) if max_range is not None else None,
        capture=str(d.get("capture", "any")),
        relative=bool(d.get("relative", False)),
    )


def piece_def_to_dict(piece: PieceDef) -> dict[str, Any]:
    return {
        "id": piece.id,
        "moves": [move_pattern_to_dict(m) for m in piece.moves],
        "royal": piece.royal,
    }


def piece_def_from_dict(d: dict[str, Any]) -> PieceDef:
    allowed = {"id", "moves", "royal"}
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"unknown piece fields: {sorted(unknown)}")
    return PieceDef(
        id=str(d.get("id", "")),
        moves=tuple(move_pattern_from_dict(m) for m in d.get("moves", ())),
        royal=bool(d.get("royal", False)),
    )


def _normalize_pattern(p: MovePattern) -> MovePattern:
    return MovePattern(
        steps=tuple(sorted(set((int(a), int(b)) for a, b in p.steps))),
        rays=tuple(sorted(set((int(a), int(b)) for a, b in p.rays))),
        max_range=int(p.max_range) if p.max_range is not None else None,
        capture=str(p.capture),
        relative=bool(p.relative),
    )


def _normalize_piece(piece: PieceDef) -> PieceDef:
    moves = tuple(
        sorted(set(_normalize_pattern(m) for m in piece.moves), key=repr)
    )
    return PieceDef(id=str(piece.id), moves=moves, royal=bool(piece.royal))


def _is_piece_mode(rs: Ruleset) -> bool:
    return rs.mode == "pieces" or bool(rs.pieces)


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
    elif win_type == "connect":
        k = 0
        directions = ()
        group_diagonal = False
        spec = replace(spec, misere=False)
    elif win_type == "expr":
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
    expr = canonical_expr(spec.expr) if spec.expr is not None else None
    return replace(
        spec,
        k=k,
        directions=directions,
        group_diagonal=bool(group_diagonal),
        placement=placement,
        movement=movement,
        expr=expr,
    )


def _normalize_objective_fields(
    win_type: str, k: int, directions: tuple[str, ...], group_diagonal: bool, misere: bool
) -> tuple[int, tuple[str, ...], bool, bool]:
    if win_type in ("majority", "area", "royal", "connect", "expr"):
        k = 0
        directions = ()
        group_diagonal = False
        if win_type in ("area", "royal", "connect"):
            misere = False
    elif win_type == "group":
        directions = ()
    elif win_type == "line":
        directions = tuple(sorted(set(directions)))
        group_diagonal = False
    return k, directions, bool(group_diagonal), bool(misere)


def normalize(rs: Ruleset) -> Ruleset:
    """Canonicalize irrelevant fields and sort collections."""
    blocked = tuple(sorted(set(rs.blocked)))
    if rs.mode == "go":
        win_type = rs.win_type if rs.win_type in ("area", "line", "group", "majority") else "area"
        k, dirs, gd, misere = _normalize_objective_fields(
            win_type, rs.k, rs.directions, rs.group_diagonal, rs.misere
        )
        return replace(
            rs,
            blocked=blocked,
            win_type=win_type,
            k=k,
            directions=dirs,
            group_diagonal=gd,
            misere=misere,
            placement=None,
            movement=None,
            capture=None,
            initial="none",
            pie_rule=False,
            p0_rules=None,
            p1_rules=None,
            pieces=(),
            initial_pieces=(),
            repetition_limit=None,
            komi=float(rs.komi),
            ko_rule=str(rs.ko_rule),
            allow_suicide=bool(rs.allow_suicide),
            passes_to_end=int(rs.passes_to_end),
            royal_check=False,
            expr=None,
        )
    if rs.mode == "pieces" or rs.pieces:
        pieces = tuple(sorted((_normalize_piece(p) for p in rs.pieces), key=lambda p: p.id))
        initial_pieces = tuple(
            sorted((int(pl), int(cell), str(pid)) for pl, cell, pid in rs.initial_pieces)
        )
        if rs.mode == "pieces":
            win_type = rs.win_type if rs.win_type in ("royal", "line", "group", "majority", "connect", "expr") else "royal"
            k, dirs, gd, misere = _normalize_objective_fields(
                win_type, rs.k, rs.directions, rs.group_diagonal, rs.misere
            )
            expr = canonical_expr(rs.expr) if rs.expr is not None else None
            return replace(
                rs,
                blocked=blocked,
                win_type=win_type,
                k=k,
                directions=dirs,
                group_diagonal=gd,
                misere=misere,
                placement=None,
                movement=None,
                capture=None,
                initial="none",
                pie_rule=False,
                p0_rules=None,
                p1_rules=None,
                pieces=pieces,
                initial_pieces=initial_pieces,
                repetition_limit=None,
                komi=0.0,
                ko_rule="simple",
                allow_suicide=False,
                passes_to_end=2,
                royal_check=bool(rs.royal_check),
                expr=expr,
            )
        return replace(rs, blocked=blocked, pieces=pieces, initial_pieces=initial_pieces)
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
        royal_check=False,
        expr=spec0.expr,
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
            expr=spec0.expr,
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
    if rs.repetition_limit != 3:
        d["repetition_limit"] = rs.repetition_limit
    if rs.pieces:
        d["pieces"] = [piece_def_to_dict(p) for p in rs.pieces]
        d["initial_pieces"] = [[pl, cell, pid] for pl, cell, pid in rs.initial_pieces]
    if rs.mode == "go":
        d["komi"] = rs.komi
        d["ko_rule"] = rs.ko_rule
        d["allow_suicide"] = rs.allow_suicide
        d["passes_to_end"] = rs.passes_to_end
    if rs.expr is not None:
        d["expr"] = rs.expr
    if rs.mode == "pieces" and rs.royal_check:
        d["royal_check"] = True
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
        "pieces",
        "initial_pieces",
        "repetition_limit",
        "komi",
        "ko_rule",
        "allow_suicide",
        "passes_to_end",
        "royal_check",
        "expr",
    }
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown ruleset fields: {sorted(unknown)}")
    p0 = player_rules_from_dict(d["p0_rules"]) if d.get("p0_rules") is not None else None
    p1 = player_rules_from_dict(d["p1_rules"]) if d.get("p1_rules") is not None else None
    pieces = tuple(piece_def_from_dict(p) for p in d.get("pieces", ()))
    initial_pieces = tuple(
        (int(item[0]), int(item[1]), str(item[2])) for item in d.get("initial_pieces", ())
    )
    repetition_limit = d.get("repetition_limit", 3)
    if repetition_limit is not None:
        repetition_limit = int(repetition_limit)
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
        pieces=pieces,
        initial_pieces=initial_pieces,
        repetition_limit=repetition_limit,
        komi=float(d.get("komi", 0.0)),
        ko_rule=str(d.get("ko_rule", "simple")),
        allow_suicide=bool(d.get("allow_suicide", False)),
        passes_to_end=int(d.get("passes_to_end", 2)),
        royal_check=bool(d.get("royal_check", False)),
        expr=canonical_expr(d["expr"]) if d.get("expr") is not None else None,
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
    elif spec.win_type == "connect":
        text = "connect edges"
    elif spec.win_type == "expr":
        text = f"expr[{describe_expr(spec.expr) if spec.expr else 'missing'}]"
    else:
        text = "majority"
    if spec.misere:
        text += " misere"
    return text


def summary(rs: Ruleset) -> str:
    rs = normalize(rs)
    if rs.mode == "go":
        return (
            f"{rs.width}x{rs.height} area-score-Go komi={rs.komi:g} ko={rs.ko_rule} "
            f"suicide={'allowed' if rs.allow_suicide else 'forbidden'} "
            f"passes={rs.passes_to_end} max_turns={rs.max_turns}"
        )
    if rs.mode == "pieces":
        ids = ",".join(p.id for p in rs.pieces)
        royals = sum(1 for p in rs.pieces if p.royal)
        obj = "royal-capture" if rs.win_type == "royal" else f"{rs.win_type}-goal"
        check = " check" if rs.royal_check else ""
        return (
            f"{rs.width}x{rs.height} {obj} pieces=[{ids}] royals={royals} "
            f"start={len(rs.initial_pieces)} mode=pieces{check} max_turns={rs.max_turns}"
        )
    bits = [f"{rs.width}x{rs.height}"]
    if rs.blocked:
        bits.append(f"{len(rs.blocked)} blocked")
    if rs.win_type == "line":
        bits.append(f"{rs.k}-in-row[{'/'.join(rs.directions)}]")
    elif rs.win_type == "group":
        bits.append(f"group>={rs.k}{'(8)' if rs.group_diagonal else '(4)'}")
    elif rs.win_type == "connect":
        bits.append("connect(X top-bottom, O left-right)")
    elif rs.win_type == "expr":
        bits.append(f"expr-goal[{describe_expr(rs.expr) if rs.expr else 'missing'}]")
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
