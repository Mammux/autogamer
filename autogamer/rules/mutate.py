"""Mutation operators over the ruleset grammar (including asymmetric rules)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .schema import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    MAX_CLASSIC_SIZE,
    MIN_SIZE,
    MODES,
    MOVEMENTS,
    PLACEMENTS,
    WIN_TYPES,
    PlayerRules,
    Ruleset,
    effective_player_rules,
    normalize,
    with_player_rules,
)
from .validate import structural_errors


def _specs(rs: Ruleset) -> tuple[PlayerRules, PlayerRules]:
    return effective_player_rules(rs, 0), effective_player_rules(rs, 1)


def _clamp_max_turns(rs: Ruleset) -> Ruleset:
    n = rs.n_cells
    if not (n <= rs.max_turns <= 4 * n):
        rs = replace(rs, max_turns=2 * n)
    return normalize(rs)


def _fix_mode(rs: Ruleset, mode: str) -> Ruleset:
    """Adjust each player's spec so ``mode`` is structurally consistent."""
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
    out = normalize(replace(out, mode=mode, initial=initial, pie_rule=pie))
    return out


def _op_resize(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    dims = [rs.width, rs.height]
    axis = int(rng.integers(2))
    new = dims[axis] + int(rng.choice([-1, 1]))
    if not (MIN_SIZE <= new <= MAX_CLASSIC_SIZE):
        return rs
    dims[axis] = new
    w, h = dims
    if w * h > MAX_CLASSIC_SIZE * MAX_CLASSIC_SIZE:
        return rs
    n = w * h
    blocked = tuple(c for c in rs.blocked if c < n)[: max(0, n - 4)]
    return _clamp_max_turns(replace(rs, width=w, height=h, blocked=blocked))


def _op_k(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type == "majority":
        return _op_win_type(rs, rng)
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


def _op_directions(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type != "line":
        return _op_win_type(rs, rng)
    d = str(rng.choice(DIRECTIONS))
    return with_player_rules(
        rs,
        replace(spec0, directions=_toggle_direction(spec0.directions, d)),
        replace(spec1, directions=_toggle_direction(spec1.directions, d)),
    )


def _op_win_type(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    others = [t for t in WIN_TYPES if t != spec0.win_type]
    t = str(rng.choice(others))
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
    mis = spec0.misere
    return with_player_rules(
        rs,
        replace(spec0, win_type=t, k=0, directions=(), group_diagonal=False, misere=mis),
        replace(spec1, win_type=t, k=0, directions=(), group_diagonal=False, misere=mis),
    )


def _op_misere(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    return with_player_rules(rs, replace(spec0, misere=not spec0.misere), replace(spec1, misere=not spec1.misere))


def _op_placement(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.placement is None and spec1.placement is None:
        return _op_mode(rs, rng)
    choices = [p for p in PLACEMENTS if not (p == spec0.placement and p == spec1.placement)]
    if not choices:
        return rs
    p = str(rng.choice(choices))
    n0 = replace(spec0, placement=p) if spec0.placement is not None else spec0
    n1 = replace(spec1, placement=p) if spec1.placement is not None else spec1
    return with_player_rules(rs, n0, n1)


def _op_movement(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.movement is None and spec1.movement is None:
        return _op_mode(rs, rng)
    choices = [m for m in MOVEMENTS if not (m == spec0.movement and m == spec1.movement)]
    if not choices:
        return rs
    m = str(rng.choice(choices))
    n0 = replace(spec0, movement=m) if spec0.movement is not None else spec0
    n1 = replace(spec1, movement=m) if spec1.movement is not None else spec1
    return with_player_rules(rs, n0, n1)


def _op_capture(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    choices = [c for c in (None,) + CAPTURES if not (c == spec0.capture and c == spec1.capture)]
    if not choices:
        return rs
    c = choices[int(rng.integers(len(choices)))]
    return with_player_rules(rs, replace(spec0, capture=c), replace(spec1, capture=c))


def _op_mode(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [m for m in MODES if m != rs.mode]
    return _fix_mode(rs, str(rng.choice(choices)))


def _op_initial(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.mode == "place":
        return _op_mode(rs, rng)
    choices = [i for i in INITIALS if i != rs.initial and (i != "none" or rs.mode != "move")]
    if not choices:
        return rs
    init = str(rng.choice(choices))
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


def _op_blocked(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    n = rs.n_cells
    blocked = set(rs.blocked)
    if blocked and (rng.random() < 0.5 or len(blocked) >= max(1, min(3, n // 5))):
        blocked.remove(int(rng.choice(sorted(blocked))))
    else:
        if len(blocked) >= max(1, min(3, n // 5)) or n - len(blocked) <= 6:
            return rs
        choices = [c for c in range(n) if c not in blocked]
        blocked.add(int(rng.choice(choices)))
    return replace(rs, blocked=tuple(sorted(blocked)))


def _op_max_turns(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    n = rs.n_cells
    choices = [t for t in (n, 2 * n, 3 * n, 4 * n) if t != rs.max_turns]
    return replace(rs, max_turns=int(rng.choice(choices)))


def _op_group_diagonal(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    spec0, spec1 = _specs(rs)
    if spec0.win_type != "group":
        return _op_win_type(rs, rng)
    gd = not spec0.group_diagonal
    return with_player_rules(rs, replace(spec0, group_diagonal=gd), replace(spec1, group_diagonal=gd))


def _tweak_spec(spec: PlayerRules, rs: Ruleset, rng: np.random.Generator) -> PlayerRules:
    """Return a spec with one random player-specific field changed."""
    w, h = rs.width, rs.height
    unblocked = rs.n_cells - len(rs.blocked)
    options: list[str] = []
    if spec.win_type == "line":
        options += ["k", "directions"]
        if spec.k > 3 or spec.k < max(w, h):
            options.append("k")
    elif spec.win_type == "group":
        options += ["k", "group_diagonal"]
    if spec.win_type != "majority":
        options.append("misere")
    options += ["capture", "placement", "movement"]
    field = str(rng.choice(options))

    if field == "k":
        hi = max(w, h) if spec.win_type == "line" else unblocked
        choices = [k for k in range(3, hi + 1) if k != spec.k]
        if not choices:
            return spec
        return replace(spec, k=int(rng.choice(choices)))
    if field == "directions":
        d = str(rng.choice(DIRECTIONS))
        return replace(spec, directions=_toggle_direction(spec.directions, d))
    if field == "group_diagonal":
        return replace(spec, group_diagonal=not spec.group_diagonal)
    if field == "misere":
        return replace(spec, misere=not spec.misere)
    if field == "capture":
        choices = [c for c in (None,) + CAPTURES if c != spec.capture]
        return replace(spec, capture=choices[int(rng.integers(len(choices)))])
    if field == "placement":
        if spec.placement is None:
            choices = list(PLACEMENTS)
        else:
            choices = [p for p in (None,) + PLACEMENTS if p != spec.placement]
        return replace(spec, placement=choices[int(rng.integers(len(choices)))])
    if field == "movement":
        if spec.movement is None:
            choices = list(MOVEMENTS)
        else:
            choices = [m for m in (None,) + MOVEMENTS if m != spec.movement]
        return replace(spec, movement=choices[int(rng.integers(len(choices)))])
    return spec


def _op_asymmetric(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    """Tweak one player's rules, or collapse an asymmetric ruleset back to symmetric."""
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


_OPERATORS = (
    (_op_resize, 1.2),
    (_op_k, 1.4),
    (_op_directions, 1.3),
    (_op_win_type, 0.8),
    (_op_misere, 0.5),
    (_op_placement, 0.9),
    (_op_movement, 0.8),
    (_op_capture, 0.9),
    (_op_mode, 0.8),
    (_op_initial, 0.5),
    (_op_pie, 0.3),
    (_op_blocked, 0.7),
    (_op_max_turns, 0.6),
    (_op_group_diagonal, 0.4),
    (_op_asymmetric, 1.4),
)
_OP_WEIGHTS = np.array([w_ for _, w_ in _OPERATORS], dtype=float)
_OP_WEIGHTS /= _OP_WEIGHTS.sum()


def mutate(rs: Ruleset, rng: np.random.Generator, n_ops: int | None = None) -> Ruleset:
    """Apply one to three random operators; caller validates the result."""
    rs = normalize(rs)
    if n_ops is None:
        r = rng.random()
        n_ops = 1 if r < 0.6 else (2 if r < 0.9 else 3)
    for _ in range(n_ops):
        idx = int(rng.choice(len(_OPERATORS), p=_OP_WEIGHTS))
        op = _OPERATORS[idx][0]
        rs = normalize(op(rs, rng))
    return _clamp_max_turns(rs)


def random_ruleset(rng: np.random.Generator, max_attempts: int = 500) -> Ruleset:
    """Sample a structurally valid random ruleset (sometimes asymmetric)."""
    for _ in range(max_attempts):
        while True:
            w = int(rng.integers(MIN_SIZE, MAX_CLASSIC_SIZE + 1))
            h = int(rng.integers(MIN_SIZE, MAX_CLASSIC_SIZE + 1))
            if w * h <= MAX_CLASSIC_SIZE * MAX_CLASSIC_SIZE:
                break
        n = w * h
        mode = str(rng.choice(MODES))
        win_type = str(rng.choice(WIN_TYPES))
        rs = Ruleset(
            width=w,
            height=h,
            win_type=win_type,
            k=0 if win_type == "majority" else int(rng.integers(3, max(4, max(w, h) + 1))),
            directions=DIRECTIONS if win_type == "line" else (),
            group_diagonal=bool(rng.integers(2)) if win_type == "group" else False,
            misere=bool(rng.integers(2)) if rng.random() < 0.3 else False,
            placement=str(rng.choice(PLACEMENTS)) if rng.random() < 0.7 else None,
            movement=str(rng.choice(MOVEMENTS)) if rng.random() < 0.7 else None,
            capture=str(rng.choice(CAPTURES)) if rng.random() < 0.4 else None,
            mode=mode,
            pie_rule=bool(rng.integers(2)) if rng.random() < 0.15 else False,
            initial=str(rng.choice(INITIALS)) if rng.random() < 0.4 else "none",
            max_turns=2 * n,
        )
        rs = _clamp_max_turns(normalize(_fix_mode(rs, mode)))
        if mode == "place":
            rs = replace(rs, initial="none", movement=None)
        elif mode == "move":
            rs = replace(rs, placement=None, initial=rs.initial if rs.initial != "none" else "checker")
        if mode == "move" and rs.initial == "none":
            rs = replace(rs, initial="checker")
        if rs.initial != "none":
            rs = replace(rs, pie_rule=False)
        spec0 = effective_player_rules(rs, 0)
        if rs.pie_rule and (rs.initial != "none" or spec0.placement is None or mode == "move"):
            rs = replace(rs, pie_rule=False)
        rs = normalize(rs)
        if rng.random() < 0.35:
            spec1 = spec0
            for _ in range(6):
                cand = _tweak_spec(spec0, rs, rng)
                if cand != spec0:
                    spec1 = cand
                    break
            rs = with_player_rules(rs, spec0, spec1)
        rs = normalize(rs)
        if not structural_errors(rs):
            return rs
    raise RuntimeError("could not sample a valid random ruleset")


def propose_mutation(rs: Ruleset, rng: np.random.Generator, max_attempts: int = 30) -> Ruleset | None:
    """Mutate and return the first structurally valid candidate, or None."""
    for _ in range(max_attempts):
        cand = mutate(rs, rng)
        if not structural_errors(cand):
            return cand
    return None
