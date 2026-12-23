"""Mutation operators over the ruleset grammar."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .schema import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    MAX_SIZE,
    MIN_SIZE,
    MODES,
    MOVEMENTS,
    PLACEMENTS,
    WIN_TYPES,
    Ruleset,
    normalize,
)
from .validate import structural_errors


def _clamp_max_turns(rs: Ruleset) -> Ruleset:
    n = rs.n_cells
    if not (n <= rs.max_turns <= 4 * n):
        return replace(rs, max_turns=2 * n)
    return rs


def _fix_mode(rs: Ruleset, mode: str) -> Ruleset:
    """Adjust fields so ``mode`` is structurally consistent."""
    rs = replace(rs, mode=mode)
    if mode == "place":
        rs = replace(
            rs,
            placement=rs.placement if rs.placement is not None else "any",
            movement=None,
            initial="none",
        )
    elif mode == "move":
        rs = replace(
            rs,
            movement=rs.movement if rs.movement is not None else "step",
            placement=None,
            initial=rs.initial if rs.initial != "none" else "checker",
            pie_rule=False,
        )
    else:
        rs = replace(
            rs,
            placement=rs.placement if rs.placement is not None else "any",
            movement=rs.movement if rs.movement is not None else "step",
        )
        if rs.initial != "none":
            rs = replace(rs, pie_rule=False)
    return rs


def _op_resize(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    dims = [rs.width, rs.height]
    axis = int(rng.integers(2))
    delta = int(rng.choice([-1, 1]))
    new = dims[axis] + delta
    if not (MIN_SIZE <= new <= MAX_SIZE):
        return rs
    dims[axis] = new
    w, h = dims
    if w * h > 36:
        return rs
    n = w * h
    blocked = tuple(c for c in rs.blocked if c < n)[: max(0, n - 4)]
    return _clamp_max_turns(replace(rs, width=w, height=h, blocked=blocked))


def _op_k(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.win_type == "majority":
        return _op_win_type(rs, rng)
    hi = max(rs.width, rs.height)
    if rs.win_type == "group":
        hi = rs.n_cells - len(rs.blocked)
    choices = [k for k in range(3, hi + 1) if k != rs.k]
    if not choices:
        return rs
    return replace(rs, k=int(rng.choice(choices)))


def _op_directions(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.win_type != "line":
        return _op_win_type(rs, rng)
    dirs = set(rs.directions)
    d = str(rng.choice(DIRECTIONS))
    if d in dirs:
        if len(dirs) > 1:
            dirs.remove(d)
    else:
        dirs.add(d)
    if not dirs:
        return rs
    return replace(rs, directions=tuple(sorted(dirs)))


def _op_win_type(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    others = [t for t in WIN_TYPES if t != rs.win_type]
    t = str(rng.choice(others))
    if t == "line":
        return replace(rs, win_type=t, k=max(3, rs.k), directions=DIRECTIONS, group_diagonal=False)
    if t == "group":
        return replace(rs, win_type=t, k=max(3, rs.k), directions=(), group_diagonal=bool(rng.integers(2)))
    return replace(rs, win_type=t, k=0, directions=(), group_diagonal=False)


def _op_misere(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    return replace(rs, misere=not rs.misere)


def _op_placement(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.placement is None:
        return _op_mode(rs, rng)
    choices = [p for p in PLACEMENTS if p != rs.placement]
    return replace(rs, placement=str(rng.choice(choices)))


def _op_movement(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    if rs.movement is None:
        return _op_mode(rs, rng)
    choices = [m for m in MOVEMENTS if m != rs.movement]
    return replace(rs, movement=str(rng.choice(choices)))


def _op_capture(rs: Ruleset, rng: np.random.Generator) -> Ruleset:
    choices = [c for c in (None,) + CAPTURES if c != rs.capture]
    return replace(rs, capture=choices[int(rng.integers(len(choices)))])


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
    if rs.initial == "none" and rs.placement is not None and rs.mode != "move":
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
    if rs.win_type != "group":
        return _op_win_type(rs, rng)
    return replace(rs, group_diagonal=not rs.group_diagonal)


_OPERATORS = (
    (_op_resize, 1.2),
    (_op_k, 1.5),
    (_op_directions, 1.4),
    (_op_win_type, 0.8),
    (_op_misere, 0.5),
    (_op_placement, 1.0),
    (_op_movement, 0.9),
    (_op_capture, 1.0),
    (_op_mode, 0.9),
    (_op_initial, 0.5),
    (_op_pie, 0.3),
    (_op_blocked, 0.7),
    (_op_max_turns, 0.6),
    (_op_group_diagonal, 0.4),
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
    """Sample a structurally valid random ruleset."""
    for _ in range(max_attempts):
        while True:
            w = int(rng.integers(MIN_SIZE, MAX_SIZE + 1))
            h = int(rng.integers(MIN_SIZE, MAX_SIZE + 1))
            if w * h <= 36:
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
        # mode-specific setup
        if mode == "place":
            rs = replace(rs, initial="none", movement=None)
        elif mode == "move":
            rs = replace(rs, placement=None, initial=rs.initial if rs.initial != "none" else "checker")
        if mode == "move" and rs.initial == "none":
            rs = replace(rs, initial="checker")
        if rs.initial != "none":
            rs = replace(rs, pie_rule=False)
        if rs.pie_rule and (rs.initial != "none" or rs.placement is None or mode == "move"):
            rs = replace(rs, pie_rule=False)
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
