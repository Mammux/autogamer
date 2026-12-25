"""Mutation operators over the full ruleset grammar.

Rulesets belong to one of three families (classic, go, pieces).  Common
operators resize boards, change blockers and move limits, and can convert a
ruleset into another family.  Family-specific operators mutate classic
objectives/abilities, Go parameters/objectives, or piece definitions/layouts/
objectives.  Every generated candidate is normalized and validated.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .schema import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    KO_RULES,
    MAX_CELLS,
    MAX_CLASSIC_SIZE,
    MAX_SIZE,
    MIN_SIZE,
    MODES,
    MOVEMENTS,
    PATTERN_CAPTURES,
    PLACEMENTS,
    MovePattern,
    PieceDef,
    PlayerRules,
    Ruleset,
    effective_player_rules,
    normalize,
    with_player_rules,
)
from autogamer.rules.program_mutate import (
    combine_exprs,
    mutate_objective_expr,
    objective_expr_from_spec,
    random_objective_expr,
)
from .validate import structural_errors

CLASSIC_MODES = ("place", "move", "both", "place_then_move")
CLASSIC_WINS = ("line", "group", "majority", "connect", "expr")
GO_WINS = ("area", "line", "group", "majority")
PIECE_WINS = ("royal", "line", "group", "majority", "connect", "expr")

_ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_KING = _ORTHO + _DIAG
_KNIGHT = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)
_LEAPER_SETS = (_KING, _KNIGHT, _ORTHO, _DIAG, ((2, 0), (-2, 0), (0, 2), (0, -2)))
_RAYS = (_ORTHO, _DIAG, _KING)
_PIECE_ID_POOL = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_KOMI_CHOICES = (0.0, 0.5, 1.5, 2.5, 3.5, 5.5, 7.5, 9.5, 12.5)


def _family(rs: Ruleset) -> str:
    if rs.mode == "go":
        return "go"
    if rs.mode == "pieces" or rs.pieces:
        return "pieces"
    return "classic"


def _specs(rs: Ruleset) -> tuple[PlayerRules, PlayerRules]:
    return effective_player_rules(rs, 0), effective_player_rules(rs, 1)


def _max_century(rs: Ruleset) -> int:
    return 8 * rs.n_cells if rs.mode == "go" else 4 * rs.n_cells


def _clamp_max_turns(rs: Ruleset) -> Ruleset:
    n = rs.n_cells
    hi = _max_century(rs)
    if not (n <= rs.max_turns <= hi):
        rs = replace(rs, max_turns=2 * n)
    return normalize(rs)


def _pick(rng: np.random.Generator, choices):
    return choices[int(rng.integers(len(choices)))]


# ---------------------------------------------------------------------------
# classic operators (single-stone games)
# ---------------------------------------------------------------------------


def _fix_mode(rs: Ruleset, mode: str) -> Ruleset:
    """Adjust each player's spec so a classic ``mode`` is consistent."""
    spec0, spec1 = _specs(rs)

    def fix(spec: PlayerRules) -> PlayerRules:
        if mode == "place":
            return replace(spec, placement=spec.placement if spec.placement is not None else "any", movement=None)
        if mode == "move":
            return replace(spec, movement=spec.movement if spec.movement is not None else "step", placement=None)
        return replace(
            spec,
            placement=spec.placement if spec.placement is not None else "any",
            movement=spec.movement if spec.movement is not None else "step",
        )

    out = with_player_rules(rs, fix(spec0), fix(spec1))
    initial = rs.initial
    pie = rs.pie_rule
    if mode == "place":
        initial = "none"
    elif mode == "move":
        pie = False
        if initial == "none":
            initial = "checker"
    if initial != "none":
        pie = False
    return normalize(replace(out, mode=mode, initial=initial, pie_rule=pie))


def _op_classic_mode(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [m for m in CLASSIC_MODES if m != rs.mode]
    return _fix_mode(rs, _pick(rng, choices))


def _op_k(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type in ("majority", "connect", "expr"):
        return _op_classic_win_type(rs, rng)
    hi = max(rs.width, rs.height) if spec0.win_type == "line" else rs.n_cells - len(rs.blocked)
    choices = [k for k in range(3, hi + 1) if not (k == spec0.k and k == spec1.k)]
    if not choices:
        return rs
    k = int(rng.choice(choices))
    return with_player_rules(rs, replace(spec0, k=k), replace(spec1, k=k))


def _toggle_direction(dirs: tuple[str, ...], d: str) -> tuple[str, ...]:
    out = set(dirs)
    if d in out:
        if len(out) > 1:
            out.remove(d)
    else:
        out.add(d)
    return tuple(sorted(out))


def _op_classic_directions(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type != "line":
        return _op_classic_win_type(rs, rng)
    d = _pick(rng, DIRECTIONS)
    return with_player_rules(
        rs,
        replace(spec0, directions=_toggle_direction(spec0.directions, d)),
        replace(spec1, directions=_toggle_direction(spec1.directions, d)),
    )


def _op_classic_win_type(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    others = [t for t in CLASSIC_WINS if t != spec0.win_type]
    t = _pick(rng, others)
    w, h = rs.width, rs.height
    if t == "line":
        k = min(max(3, spec0.k), max(w, h))
        return with_player_rules(
            rs,
            replace(spec0, win_type=t, k=k, directions=DIRECTIONS, group_diagonal=False),
            replace(spec1, win_type=t, k=k, directions=DIRECTIONS, group_diagonal=False),
        )
    if t == "group":
        unblocked = rs.n_cells - len(rs.blocked)
        k = min(max(3, spec0.k), unblocked)
        gd = bool(rng.integers(2))
        return with_player_rules(
            rs,
            replace(spec0, win_type=t, k=k, directions=(), group_diagonal=gd),
            replace(spec1, win_type=t, k=k, directions=(), group_diagonal=gd),
        )
    if t == "connect":
        return with_player_rules(
            rs,
            replace(spec0, win_type=t, k=0, directions=(), group_diagonal=False, misere=False),
            replace(spec1, win_type=t, k=0, directions=(), group_diagonal=False, misere=False),
        )
    if t == "expr":
        def conv(spec: PlayerRules) -> PlayerRules:
            base = objective_expr_from_spec(spec, rs, rng)
            if rng.random() < 0.5:
                base = combine_exprs(base, random_objective_expr(rs, rng), rng)
            return replace(
                spec, win_type="expr", k=0, directions=(), group_diagonal=False, misere=False, expr=base
            )

        if spec0 == spec1:
            c0 = conv(spec0)
            return with_player_rules(rs, c0, c0)
        return with_player_rules(rs, conv(spec0), conv(spec1))
    mis = spec0.misere
    return with_player_rules(
        rs,
        replace(spec0, win_type=t, k=0, directions=(), group_diagonal=False, misere=mis),
        replace(spec1, win_type=t, k=0, directions=(), group_diagonal=False, misere=mis),
    )


def _op_misere(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type in ("connect", "expr"):
        return _op_classic_win_type(rs, rng)
    return with_player_rules(rs, replace(spec0, misere=not spec0.misere), replace(spec1, misere=not spec1.misere))


def _op_objective_expr(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    """Convert an objective to a bounded expression or mutate its AST."""
    spec0, spec1 = _specs(rs)

    def convert(spec: PlayerRules) -> PlayerRules:
        if spec.win_type == "expr" and spec.expr is not None:
            new_expr = mutate_objective_expr(spec.expr, rs, rng)
        else:
            base = objective_expr_from_spec(spec, rs, rng)
            if rng.random() < 0.45:
                base = combine_exprs(base, random_objective_expr(rs, rng), rng)
            new_expr = base
        return replace(
            spec,
            win_type="expr",
            k=0,
            directions=(),
            group_diagonal=False,
            misere=False,
            expr=new_expr,
        )

    if spec0 == spec1:
        c0 = convert(spec0)
        return with_player_rules(rs, c0, c0)
    return with_player_rules(rs, convert(spec0), convert(spec1))


def _op_piece_expr(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.win_type == "expr" and rs.expr is not None:
        new_expr = mutate_objective_expr(rs.expr, rs, rng)
    else:
        new_expr = random_objective_expr(rs, rng)
    return normalize(
        replace(
            rs,
            win_type="expr",
            k=0,
            directions=(),
            group_diagonal=False,
            misere=False,
            expr=new_expr,
        )
    )


def _op_placement(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.placement is None and spec1.placement is None:
        return _op_classic_mode(rs, rng)
    choices = [p for p in PLACEMENTS if not (p == spec0.placement and p == spec1.placement)]
    if not choices:
        return rs
    p = _pick(rng, choices)
    n0 = replace(spec0, placement=p) if spec0.placement is not None else spec0
    n1 = replace(spec1, placement=p) if spec1.placement is not None else spec1
    return with_player_rules(rs, n0, n1)


def _op_movement(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.movement is None and spec1.movement is None:
        return _op_classic_mode(rs, rng)
    choices = [m for m in MOVEMENTS if not (m == spec0.movement and m == spec1.movement)]
    if not choices:
        return rs
    m = _pick(rng, choices)
    n0 = replace(spec0, movement=m) if spec0.movement is not None else spec0
    n1 = replace(spec1, movement=m) if spec1.movement is not None else spec1
    return with_player_rules(rs, n0, n1)


def _op_capture(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    choices = [c for c in (None,) + CAPTURES if not (c == spec0.capture and c == spec1.capture)]
    if not choices:
        return rs
    c = _pick(rng, choices)
    return with_player_rules(rs, replace(spec0, capture=c), replace(spec1, capture=c))


def _op_initial(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.mode == "place":
        return _op_classic_mode(rs, rng)
    choices = [i for i in INITIALS if i != rs.initial and (i != "none" or rs.mode != "move")]
    if not choices:
        return rs
    init = _pick(rng, choices)
    out = replace(rs, initial=init)
    if init != "none":
        out = replace(out, pie_rule=False)
    return out


def _op_pie(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.pie_rule:
        return replace(rs, pie_rule=False)
    spec0, _spec1 = _specs(rs)
    if rs.initial == "none" and spec0.placement is not None and rs.mode != "move":
        return replace(rs, pie_rule=True)
    return rs


def _op_group_diagonal(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type != "group":
        return _op_classic_win_type(rs, rng)
    gd = not spec0.group_diagonal
    return with_player_rules(rs, replace(spec0, group_diagonal=gd), replace(spec1, group_diagonal=gd))


def _tweak_spec(spec: PlayerRules, rs: Ruleset, rng: np.random.Generator) -> PlayerRules:
    """Return a classic spec with one random player-specific field changed."""
    w, h = rs.width, rs.height
    unblocked = rs.n_cells - len(rs.blocked)
    options: list[str] = []
    if spec.win_type == "line":
        options += ["k", "directions", "k"]
    elif spec.win_type == "group":
        options += ["k", "group_diagonal"]
    if spec.win_type == "expr":
        options += ["expr", "expr"]
    else:
        options.append("expr")
    if spec.win_type == "majority":
        pass
    elif spec.win_type not in ("connect", "expr"):
        options.append("misere")
    options += ["capture", "placement", "movement"]
    field = _pick(rng, options)

    if field == "k":
        hi = max(w, h) if spec.win_type == "line" else unblocked
        choices = [k for k in range(3, hi + 1) if k != spec.k]
        if not choices:
            return spec
        return replace(spec, k=int(rng.choice(choices)))
    if field == "directions":
        d = _pick(rng, DIRECTIONS)
        return replace(spec, directions=_toggle_direction(spec.directions, d))
    if field == "group_diagonal":
        return replace(spec, group_diagonal=not spec.group_diagonal)
    if field == "misere":
        return replace(spec, misere=not spec.misere)
    if field == "capture":
        choices = [c for c in (None,) + CAPTURES if c != spec.capture]
        return replace(spec, capture=_pick(rng, choices))
    if field == "placement":
        if spec.placement is None:
            choices = list(PLACEMENTS)
        else:
            choices = [p for p in (None,) + PLACEMENTS if p != spec.placement]
        return replace(spec, placement=_pick(rng, choices))
    if field == "movement":
        if spec.movement is None:
            choices = list(MOVEMENTS)
        else:
            choices = [m for m in (None,) + MOVEMENTS if m != spec.movement]
        return replace(spec, movement=_pick(rng, choices))
    if field == "expr":
        if spec.win_type == "expr" and spec.expr is not None:
            return replace(spec, expr=mutate_objective_expr(spec.expr, rs, rng))
        base = objective_expr_from_spec(spec, rs, rng)
        if rng.random() < 0.45:
            base = combine_exprs(base, random_objective_expr(rs, rng), rng)
        return replace(
            spec,
            win_type="expr",
            k=0,
            directions=(),
            group_diagonal=False,
            misere=False,
            expr=base,
        )
    return spec


def _op_asymmetric(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    """Tweak one player's classic rules, or collapse asymmetric rules back."""
    spec0, spec1 = _specs(rs)
    if spec0 != spec1 and rng.random() < 0.25:
        if rng.random() < 0.5:
            return with_player_rules(rs, spec0, spec0)
        return with_player_rules(rs, spec1, spec1)
    for _ in range(4):
        if rng.random() < 0.5:
            cand = _tweak_spec(spec0, rs, rng)
            if cand != spec0:
                return with_player_rules(rs, cand, spec1)
        else:
            cand = _tweak_spec(spec1, rs, rng)
            if cand != spec1:
                return with_player_rules(rs, spec0, cand)
    return rs


# ---------------------------------------------------------------------------
# common operators and family generators
# ---------------------------------------------------------------------------


def _op_resize(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    dims = [rs.width, rs.height]
    axis = int(rng.integers(2))
    new = dims[axis] + int(rng.choice([-1, 1]))
    cap = MAX_CLASSIC_SIZE if _family(rs) == "classic" else MAX_SIZE
    if not (MIN_SIZE <= new <= cap):
        return rs
    dims[axis] = new
    w, h = dims
    max_cells = MAX_CLASSIC_SIZE * MAX_CLASSIC_SIZE if _family(rs) == "classic" else MAX_CELLS
    if w * h > max_cells:
        return rs
    n = w * h
    blocked = tuple(c for c in rs.blocked if c < n)[: max(0, min(3, n // 5))]
    initial_pieces = tuple(p for p in rs.initial_pieces if p[1] < n)
    out = replace(rs, width=w, height=h, blocked=blocked, initial_pieces=initial_pieces)
    # keep max_turns in range for the new board
    hi = _max_century(out)
    if out.max_turns < n:
        out = replace(out, max_turns=min(hi, 2 * n))
    elif out.max_turns > hi:
        out = replace(out, max_turns=hi)
    return out


def _op_blocked(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    n = rs.n_cells
    blocked = set(rs.blocked)
    limit = max(1, min(3, n // 5))
    if blocked and (rng.random() < 0.5 or len(blocked) >= limit):
        blocked.remove(_pick(rng, sorted(blocked)))
    else:
        if len(blocked) >= limit or n - len(blocked) <= 6:
            return rs
        occupied = {cell for _pl, cell, _pid in rs.initial_pieces}
        choices = [c for c in range(n) if c not in blocked and c not in occupied]
        if not choices:
            return rs
        blocked.add(_pick(rng, choices))
    return replace(rs, blocked=tuple(sorted(blocked)))


def _op_max_turns(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    n = rs.n_cells
    multipliers = (1, 2, 3, 4, 6, 8) if rs.mode == "go" else (1, 2, 3, 4)
    choices = [m * n for m in multipliers if m * n != rs.max_turns]
    if not choices:
        return rs
    return replace(rs, max_turns=int(rng.choice(choices)))


def _random_pattern(rng: np.random.Generator) -> MovePattern:
    if rng.random() < 0.55:
        steps = tuple(sorted(set(_pick(rng, _LEAPER_SETS))))
        capture = _pick(rng, ("any", "any", "any", "empty", "capture"))
        relative = bool(rng.random() < 0.15)
        return MovePattern(steps=steps, capture=capture, relative=relative)
    rays = tuple(sorted(set(_pick(rng, _RAYS))))
    max_range = None if rng.random() < 0.65 else int(rng.integers(1, 5))
    capture = _pick(rng, ("any", "any", "any", "empty", "capture"))
    relative = bool(rng.random() < 0.15)
    return MovePattern(rays=rays, max_range=max_range, capture=capture, relative=relative)


def _random_piece_def(rng: np.random.Generator, pid: str, royal: bool = False) -> PieceDef:
    count = 1 if royal else int(rng.integers(1, 4))
    moves = tuple(_random_pattern(rng) for _ in range(count))
    return PieceDef(id=pid, moves=moves, royal=royal)


def _free_cells(rs: Ruleset, occupied: set[int]) -> list[int]:
    return [c for c in range(rs.n_cells) if c not in rs.blocked and c not in occupied]


def _piece_position_sane(rs: Ruleset) -> bool:
    """Reject piece layouts where the first player wins immediately / already won."""
    if not (rs.mode == "pieces" or rs.pieces):
        return True
    try:
        from autogamer.engine.game import compile_rules, initial_state, legal_actions, step

        compiled = compile_rules(rs)
        st = initial_state(compiled)
        if st.result != -1:
            return False
        acts = legal_actions(compiled, st)
        if not acts:
            return False
        for a in acts:
            if step(compiled, st, a).result == 0:
                return False
    except Exception:
        return False
    return True


def _player_region_cells(rs: Ruleset, player: int, occupied: set[int]) -> list[int]:
    """Free cells preferring each player's own half, falling back to all free cells."""
    free = _free_cells(rs, occupied)
    if rs.height < 6:
        return free
    if player == 0:
        own = [c for c in free if c // rs.width >= rs.height // 2]
    else:
        own = [c for c in free if c // rs.width < rs.height // 2]
    return own or free


def _pick_objective(
    rng: np.random.Generator, rs: Ruleset, allowed: tuple[str, ...]
) -> dict:
    wt = _pick(rng, allowed)
    w, h = rs.width, rs.height
    if wt == "line":
        hi = max(3, max(w, h))
        k = int(rng.integers(3, hi + 1))
        dirs = tuple(sorted(d for d in DIRECTIONS if rng.random() < 0.65))
        if not dirs:
            dirs = (DIRECTIONS[int(rng.integers(len(DIRECTIONS)))],)
        return {"win_type": wt, "k": k, "directions": dirs, "group_diagonal": False,
                "misere": bool(rng.random() < 0.15)}
    if wt == "group":
        unblocked = rs.n_cells - len(rs.blocked)
        k = int(rng.integers(3, max(4, min(unblocked, 6) + 1)))
        return {"win_type": wt, "k": k, "directions": (), "group_diagonal": bool(rng.integers(2)),
                "misere": bool(rng.random() < 0.15)}
    if wt == "majority":
        return {"win_type": wt, "k": 0, "directions": (), "group_diagonal": False,
                "misere": bool(rng.random() < 0.2)}
    if wt == "connect":
        return {"win_type": wt, "k": 0, "directions": (), "group_diagonal": False, "misere": False}
    return {"win_type": wt, "k": 0, "directions": (), "group_diagonal": False, "misere": False}


def _make_classic_like(
    width: int, height: int, blocked: tuple[int, ...], rng: np.random.Generator
) -> Ruleset | None:
    n = width * height
    for _ in range(40):
        mode = _pick(rng, CLASSIC_MODES)
        wt = _pick(rng, CLASSIC_WINS)
        rs = Ruleset(
            width=width,
            height=height,
            blocked=blocked,
            win_type=wt,
            k=0 if wt in ("majority", "connect", "expr") else int(rng.integers(3, max(4, max(width, height) + 1))),
            directions=DIRECTIONS if wt == "line" else (),
            group_diagonal=bool(rng.integers(2)) if wt == "group" else False,
            misere=(
                bool(rng.random() < 0.15)
                if wt == "majority"
                else (False if wt in ("connect", "expr") else bool(rng.random() < 0.25))
            ),
            placement=_pick(rng, PLACEMENTS) if rng.random() < 0.8 else None,
            movement=_pick(rng, MOVEMENTS) if rng.random() < 0.75 else None,
            capture=_pick(rng, (None, "replacement", "custodian", "flip")) if rng.random() < 0.45 else None,
            mode=mode,
            pie_rule=bool(rng.random() < 0.15),
            initial=_pick(rng, INITIALS) if mode != "place" and rng.random() < 0.4 else "none",
            max_turns=2 * n,
        )
        if wt == "expr":
            rs = replace(rs, expr=random_objective_expr(rs, rng))
        rs = _clamp_max_turns(_fix_mode(rs, mode))
        if rs.mode == "place":
            rs = replace(rs, initial="none", movement=None)
        elif rs.mode == "move":
            rs = replace(rs, placement=None, initial=rs.initial if rs.initial != "none" else "checker")
        if rs.initial != "none":
            rs = replace(rs, pie_rule=False)
        if rs.pie_rule:
            spec0 = effective_player_rules(rs, 0)
            if rs.initial != "none" or spec0.placement is None or rs.mode == "move":
                rs = replace(rs, pie_rule=False)
        rs = normalize(rs)
        if rng.random() < 0.35:
            spec0 = effective_player_rules(rs, 0)
            spec1 = spec0
            for _ in range(6):
                cand = _tweak_spec(spec0, rs, rng)
                if cand != spec0:
                    spec1 = cand
                    break
            rs = with_player_rules(rs, spec0, spec1)
        if not structural_errors(rs):
            return rs
    return None


def _make_go_like(
    width: int, height: int, blocked: tuple[int, ...], rng: np.random.Generator
) -> Ruleset | None:
    n = width * height
    for _ in range(40):
        wt = _pick(rng, ("area", "area", "area", "line", "group", "majority"))
        rs = Ruleset(width=width, height=height, blocked=blocked, mode="go", win_type=wt)
        obj = _pick_objective(rng, rs, (wt,))
        rs = replace(
            rs,
            win_type=obj["win_type"],
            k=obj["k"],
            directions=obj["directions"],
            group_diagonal=obj["group_diagonal"],
            misere=obj["misere"] if wt != "area" else False,
            komi=float(_pick(rng, _KOMI_CHOICES)),
            ko_rule=_pick(rng, ("simple", "simple", "superko", "none")),
            allow_suicide=bool(rng.random() < 0.15),
            passes_to_end=int(_pick(rng, (1, 2, 2, 2, 3))),
            max_turns=int(_pick(rng, (2, 3, 4, 6, 8))) * n,
            repetition_limit=None,
        )
        rs = normalize(rs)
        if not structural_errors(rs):
            return rs
    return None


def _make_piece_like(
    width: int, height: int, blocked: tuple[int, ...], rng: np.random.Generator
) -> Ruleset | None:
    n = width * height
    for _ in range(50):
        rs_base = Ruleset(width=width, height=height, blocked=blocked, mode="pieces")
        wt = _pick(rng, ("royal", "royal", "royal", "line", "line", "group", "majority", "connect", "expr"))
        obj = _pick_objective(rng, rs_base, (wt,))
        if wt == "royal":
            obj = {"win_type": "royal", "k": 0, "directions": (), "group_diagonal": False, "misere": False}
        # one royal piece type plus 2-5 other random types
        ids = list(_PIECE_ID_POOL)
        king_id = ids.pop(0)
        pieces = [_random_piece_def(rng, king_id, royal=True)]
        n_other = int(rng.integers(2, 6))
        for _ in range(n_other):
            pid = ids.pop(0)
            pieces.append(_random_piece_def(rng, pid, royal=False))
        rs = replace(
            rs_base,
            win_type=obj["win_type"],
            k=obj["k"],
            directions=obj["directions"],
            group_diagonal=obj["group_diagonal"],
            misere=obj["misere"],
            pieces=tuple(pieces),
            max_turns=int(_pick(rng, (2, 3, 4))) * n,
            repetition_limit=None,
        )
        occupied: set[int] = set()
        initial: list[tuple[int, int, str]] = []
        # one royal per player, generally in their own half
        for pl in (0, 1):
            free = _player_region_cells(rs, pl, occupied)
            if not free:
                break
            cell = _pick(rng, free)
            occupied.add(cell)
            initial.append((pl, cell, king_id))
        if len(initial) < 2:
            continue
        extra_types = [p.id for p in pieces if not p.royal]
        for pl in (0, 1):
            count = int(rng.integers(0, min(5, max(1, (n - len(occupied)) // 4)) + 1))
            for _ in range(count):
                free = _player_region_cells(rs, pl, occupied)
                if not free:
                    break
                cell = _pick(rng, free)
                occupied.add(cell)
                initial.append((pl, cell, _pick(rng, extra_types)))
        rs = replace(rs, initial_pieces=tuple(initial))
        if wt == "expr":
            rs = replace(rs, expr=random_objective_expr(rs, rng))
        rs = normalize(rs)
        if not structural_errors(rs) and _piece_position_sane(rs):
            return rs
    return None


def _make_family(
    family: str, width: int, height: int, blocked: tuple[int, ...], rng: np.random.Generator
) -> Ruleset | None:
    if family == "go":
        return _make_go_like(width, height, blocked, rng)
    if family == "pieces":
        return _make_piece_like(width, height, blocked, rng)
    return _make_classic_like(width, height, blocked, rng)


def _op_convert_family(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    current = _family(rs)
    others = [f for f in ("classic", "go", "pieces") if f != current]
    # Prefer converting to another family, biasing toward go/pieces from classic.
    target = _pick(rng, others)
    cand = _make_family(target, rs.width, rs.height, rs.blocked, rng)
    return cand if cand is not None else rs


# ---------------------------------------------------------------------------
# Go-specific operators
# ---------------------------------------------------------------------------


def _op_go_komi(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [k for k in _KOMI_CHOICES if k != rs.komi]
    return replace(rs, komi=float(_pick(rng, choices)))


def _op_go_ko(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [k for k in KO_RULES if k != rs.ko_rule]
    return replace(rs, ko_rule=_pick(rng, choices))


def _op_go_suicide(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    return replace(rs, allow_suicide=not rs.allow_suicide)


def _op_go_passes(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [p for p in (1, 2, 3, 4) if p != rs.passes_to_end]
    return replace(rs, passes_to_end=int(_pick(rng, choices)))


def _op_go_objective(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [w for w in GO_WINS if w != rs.win_type]
    wt = _pick(rng, choices)
    obj = _pick_objective(rng, rs, (wt,))
    return replace(rs, **obj)


# ---------------------------------------------------------------------------
# Piece-specific operators
# ---------------------------------------------------------------------------


def _tweak_pattern(pat: MovePattern, rng: np.random.Generator) -> MovePattern:
    steps = set(pat.steps)
    rays = set(pat.rays)
    capture = pat.capture
    max_range = pat.max_range
    relative = pat.relative
    action = int(rng.integers(7))
    if action == 0:  # add a leaper offset
        options = sorted(set(_KING + _KNIGHT))
        for _ in range(5):
            dx, dy = _pick(rng, options)
            if (dx, dy) not in steps:
                steps.add((dx, dy))
                break
        if not steps and not rays:
            steps.add((1, 0))
    elif action == 1 and steps:
        steps.remove(_pick(rng, sorted(steps)))
    elif action == 2:  # add a ray direction
        options = [v for v in _KING if v not in rays]
        if options:
            rays.add(_pick(rng, options))
        if not steps and not rays:
            rays.add((1, 0))
    elif action == 3 and rays:
        rays.remove(_pick(rng, sorted(rays)))
    elif action == 4:
        capture = _pick(rng, [c for c in PATTERN_CAPTURES if c != capture] or [capture])
    elif action == 5 and rays:
        ranges = [None, 1, 2, 3, 4, 6]
        max_range = _pick(rng, [r for r in ranges if r != pat.max_range])
    else:
        relative = not relative
    return MovePattern(
        steps=tuple(sorted(steps)),
        rays=tuple(sorted(rays)),
        max_range=max_range if rays else None,
        capture=capture,
        relative=relative,
    )


def _op_piece_moves(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    pieces = list(rs.pieces)
    if not pieces:
        return rs
    idx = int(rng.integers(len(pieces)))
    piece = pieces[idx]
    moves = list(piece.moves)
    action = int(rng.integers(5))
    if action == 0 and len(moves) < 4:
        moves.append(_random_pattern(rng))
    elif action == 1 and len(moves) > 1:
        moves.pop(int(rng.integers(len(moves))))
    elif action == 2 and moves:
        j = int(rng.integers(len(moves)))
        moves[j] = _tweak_pattern(moves[j], rng)
    elif action == 3:
        # toggle the royal flag, keeping at least one royal def
        royal_count = sum(1 for p in pieces if p.royal)
        if not piece.royal or royal_count > 1:
            pieces[idx] = replace(piece, moves=tuple(moves), royal=not piece.royal)
            return normalize(replace(rs, pieces=tuple(pieces)))
    else:
        # replace one piece's entire move set with fresh random patterns
        moves = [_random_pattern(rng) for _ in range(int(rng.integers(1, 4)))]
    moves = [m for m in moves if m.steps or m.rays]
    if not moves:
        moves = [_random_pattern(rng)]
    pieces[idx] = replace(piece, moves=tuple(moves))
    return normalize(replace(rs, pieces=tuple(pieces)))


def _op_piece_set(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    pieces = list(rs.pieces)
    if not pieces:
        return rs
    ids = {p.id for p in pieces}
    action = int(rng.integers(3))
    if action == 0 and len(pieces) < 8:
        avail = [c for c in _PIECE_ID_POOL if c not in ids]
        if avail:
            pid = _pick(rng, avail)
            pieces.append(_random_piece_def(rng, pid, royal=bool(rng.random() < 0.15)))
    elif action == 1 and len(pieces) > 1:
        # remove a non-royal type if possible, plus its stones
        removable = [p.id for p in pieces if not p.royal] or [pieces[0].id]
        pid = _pick(rng, removable)
        if sum(1 for p in pieces if p.royal and p.id != pid) == 0 and rs.win_type == "royal":
            return rs
        pieces = [p for p in pieces if p.id != pid]
        initial = tuple(item for item in rs.initial_pieces if item[2] != pid)
        return normalize(replace(rs, pieces=tuple(pieces), initial_pieces=initial))
    else:
        idx = int(rng.integers(len(pieces)))
        piece = pieces[idx]
        royal_count = sum(1 for p in pieces if p.royal)
        if piece.royal and royal_count <= 1 and rs.win_type == "royal":
            pass
        else:
            pieces[idx] = replace(piece, royal=not piece.royal)
    return normalize(replace(rs, pieces=tuple(pieces)))


def _ensure_royals(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    pieces = list(rs.pieces)
    royal_ids = {p.id for p in pieces if p.royal}
    occupied = {cell for _pl, cell, _pid in rs.initial_pieces}
    initial = list(rs.initial_pieces)
    if not royal_ids:
        ids = {p.id for p in pieces}
        avail = [c for c in _PIECE_ID_POOL if c not in ids]
        if not avail:
            return rs
        king_id = avail[0]
        pieces.append(PieceDef(id=king_id, moves=(MovePattern(steps=_KING),), royal=True))
        royal_ids = {king_id}
    else:
        king_id = sorted(royal_ids)[0]
    for pl in (0, 1):
        if any(pl == ipl and ipid in royal_ids for ipl, _cell, ipid in initial):
            continue
        free = [c for c in range(rs.n_cells) if c not in rs.blocked and c not in occupied]
        if not free:
            return rs
        cell = _pick(rng, free)
        occupied.add(cell)
        initial.append((pl, cell, king_id))
    return normalize(replace(rs, pieces=tuple(pieces), initial_pieces=tuple(initial)))


def _op_piece_objective(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [w for w in PIECE_WINS if w != rs.win_type]
    wt = _pick(rng, choices)
    if wt == "expr":
        return _op_piece_expr(rs, rng)
    obj = _pick_objective(rng, rs, (wt,))
    if wt == "royal":
        obj = {"win_type": "royal", "k": 0, "directions": (), "group_diagonal": False, "misere": False}
    out = normalize(replace(rs, **obj, expr=None))
    if wt == "royal":
        out = _ensure_royals(out, rng)
    return out


def _op_piece_layout(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    pieces = list(rs.pieces)
    if not pieces:
        return rs
    initial = list(rs.initial_pieces)
    occupied = {cell for _pl, cell, _pid in initial}
    id_to_piece = {p.id: p for p in pieces}
    action = int(rng.integers(4))
    if action == 0 and initial:
        # move one piece to a free cell
        j = int(rng.integers(len(initial)))
        pl, cell, pid = initial[j]
        if id_to_piece[pid].royal and rs.win_type == "royal" and sum(
            1 for pl2, _c, pid2 in initial if pl2 == pl and id_to_piece[pid2].royal
        ) <= 1:
            return rs
        free = [c for c in range(rs.n_cells) if c not in rs.blocked and c not in occupied]
        if not free:
            return rs
        occupied.discard(cell)
        new_cell = _pick(rng, free)
        initial[j] = (pl, new_cell, pid)
    elif action == 1 and len(initial) < rs.n_cells - len(rs.blocked) - 1:
        # add an extra piece
        free = [c for c in range(rs.n_cells) if c not in rs.blocked and c not in occupied]
        if not free:
            return rs
        pl = int(rng.integers(2))
        pid = _pick(rng, [p.id for p in pieces])
        cell = _pick(rng, free)
        initial.append((pl, cell, pid))
        occupied.add(cell)
    elif action == 2 and len(initial) > 2:
        # remove a piece unless it would remove a player's only royal
        j = int(rng.integers(len(initial)))
        pl, _cell, pid = initial[j]
        if id_to_piece[pid].royal and rs.win_type == "royal" and sum(
            1 for pl2, _c, pid2 in initial if pl2 == pl and id_to_piece[pid2].royal
        ) <= 1:
            return rs
        initial.pop(j)
    else:
        # change a piece's type
        if not initial:
            return rs
        j = int(rng.integers(len(initial)))
        pl, cell, pid = initial[j]
        choices = [p.id for p in pieces if p.id != pid]
        if not choices:
            return rs
        new_pid = _pick(rng, choices)
        if id_to_piece[pid].royal and rs.win_type == "royal" and sum(
            1 for pl2, _c, pid2 in initial if pl2 == pl and id_to_piece[pid2].royal
        ) <= 1 and not id_to_piece[new_pid].royal:
            return rs
        initial[j] = (pl, cell, new_pid)
    return normalize(replace(rs, initial_pieces=tuple(initial)))


# ---------------------------------------------------------------------------
# operator tables and public API
# ---------------------------------------------------------------------------

_COMMON_OPERATORS = (
    ("convert_family", _op_convert_family, 1.8),
    ("resize", _op_resize, 1.0),
    ("blocked", _op_blocked, 0.6),
    ("max_turns", _op_max_turns, 0.5),
)

_CLASSIC_OPERATORS = (
    ("classic_mode", _op_classic_mode, 0.8),
    ("k", _op_k, 1.4),
    ("classic_directions", _op_classic_directions, 1.3),
    ("classic_win_type", _op_classic_win_type, 0.8),
    ("misere", _op_misere, 0.5),
    ("placement", _op_placement, 0.9),
    ("movement", _op_movement, 0.8),
    ("capture", _op_capture, 0.9),
    ("initial", _op_initial, 0.5),
    ("pie", _op_pie, 0.3),
    ("group_diagonal", _op_group_diagonal, 0.4),
    ("asymmetric", _op_asymmetric, 1.4),
    ("objective_expr", _op_objective_expr, 0.9),
)

_GO_OPERATORS = (
    ("go_objective", _op_go_objective, 1.2),
    ("go_komi", _op_go_komi, 1.0),
    ("go_ko", _op_go_ko, 0.9),
    ("go_suicide", _op_go_suicide, 0.5),
    ("go_passes", _op_go_passes, 0.7),
)

_PIECE_OPERATORS = (
    ("piece_objective", _op_piece_objective, 1.0),
    ("piece_moves", _op_piece_moves, 2.0),
    ("piece_set", _op_piece_set, 1.2),
    ("piece_layout", _op_piece_layout, 1.8),
    ("piece_objective_expr", _op_piece_expr, 0.7),
)

OPERATOR_NAMES = tuple(
    name
    for name, _fn, _w in (
        _COMMON_OPERATORS + _CLASSIC_OPERATORS + _GO_OPERATORS + _PIECE_OPERATORS
    )
)


def _ops_for(rs: Ruleset):
    family = _family(rs)
    ops = list(_COMMON_OPERATORS)
    if family == "go":
        ops += list(_GO_OPERATORS)
    elif family == "pieces":
        ops += list(_PIECE_OPERATORS)
    else:
        ops += list(_CLASSIC_OPERATORS)
    weights = np.array([w for _, _, w in ops], dtype=float)
    weights /= weights.sum()
    return [(name, fn) for name, fn, _w in ops], weights


def mutate_with_names(
    rs: Ruleset,
    rng: np.random.Generator,
    n_ops: int | None = None,
    operator_weights: dict[str, float] | None = None,
) -> tuple[Ruleset, list[str]]:
    """Apply one to three operators, returning the ruleset and applied op names."""
    rs = normalize(rs)
    if n_ops is None:
        r = rng.random()
        n_ops = 1 if r < 0.6 else (2 if r < 0.9 else 3)
    used: list[str] = []
    for _ in range(n_ops):
        ops, weights = _ops_for(rs)
        weights = np.array(weights, dtype=float)
        if operator_weights:
            for i, (name, _fn) in enumerate(ops):
                weights[i] *= max(0.05, min(10.0, float(operator_weights.get(name, 1.0))))
            weights /= weights.sum()
        idx = int(rng.choice(len(ops), p=weights))
        name, fn = ops[idx]
        rs = normalize(fn(rs, rng))
        used.append(name)
    return _clamp_max_turns(rs), used


def mutate(
    rs: Ruleset,
    rng: np.random.Generator,
    n_ops: int | None = None,
    operator_weights: dict[str, float] | None = None,
) -> Ruleset:
    """Apply one to three random operators; caller validates the result."""
    out, _used = mutate_with_names(rs, rng, n_ops=n_ops, operator_weights=operator_weights)
    return out


def random_ruleset(rng: np.random.Generator, max_attempts: int = 200) -> Ruleset:
    """Sample a structurally valid ruleset from any family."""
    for _ in range(max_attempts):
        family = _pick(rng, ("classic", "classic", "go", "pieces"))
        max_dim = MAX_CLASSIC_SIZE if family == "classic" else 7
        while True:
            w = int(rng.integers(MIN_SIZE, max_dim + 1))
            h = int(rng.integers(MIN_SIZE, max_dim + 1))
            if family == "classic" and w * h <= MAX_CLASSIC_SIZE * MAX_CLASSIC_SIZE:
                break
            if family != "classic" and w * h <= 49:
                break
        blocked: tuple[int, ...] = ()
        if rng.random() < 0.2 and w * h > 12:
            choices = list(range(w * h))
            k = int(rng.integers(1, 3))
            blocked = tuple(sorted(_pick(rng, choices) for _ in range(k)))
        cand = _make_family(family, w, h, blocked, rng)
        if cand is not None and not structural_errors(cand):
            if (cand.mode == "pieces" or cand.pieces) and not _piece_position_sane(cand):
                continue
            return normalize(cand)
    raise RuntimeError("could not sample a valid random ruleset")


def propose_mutation_named(
    rs: Ruleset,
    rng: np.random.Generator,
    max_attempts: int = 40,
    operator_weights: dict[str, float] | None = None,
    n_ops: int | None = None,
) -> tuple[Ruleset, list[str]] | None:
    """Mutate and return the first structurally valid (candidate, ops) or None."""
    for _ in range(max_attempts):
        cand, used = mutate_with_names(
            rs, rng, n_ops=n_ops, operator_weights=operator_weights
        )
        if structural_errors(cand):
            continue
        if (cand.mode == "pieces" or cand.pieces) and not _piece_position_sane(cand):
            continue
        return cand, used
    return None


def propose_mutation(
    rs: Ruleset,
    rng: np.random.Generator,
    max_attempts: int = 40,
    operator_weights: dict[str, float] | None = None,
    n_ops: int | None = None,
) -> Ruleset | None:
    """Mutate and return the first structurally valid candidate, or None."""
    res = propose_mutation_named(
        rs,
        rng,
        max_attempts=max_attempts,
        operator_weights=operator_weights,
        n_ops=n_ops,
    )
    return res[0] if res is not None else None
