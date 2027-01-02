"""Program-native mutation operators for rule-program search.

All operators edit canonical program dictionaries directly (board/setup/players,
module expressions/triggers/scoring) and resynchronize derived modules with
``sync_program_modules`` where base fields changed.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from .complexity import program_complexity
from .expr import call, canonical_expr, const, validate_expr, var
from .geometry import HEX_AXES
from .program import canonical_program, compile_program, program_hash
from .program_modules import ProgramPlayer, program_players, sync_program_modules
from .program_mutate import (
    MAX_EXPR_NODES,
    combine_exprs,
    mutate_objective_expr,
    objective_expr_from_spec,
    random_objective_expr,
    random_primitive_expr,
)
from .program_validate import structural_program_errors

from .constants import (
    CAPTURES,
    DIRECTIONS,
    INITIALS,
    KO_RULES,
    MOVEMENTS,
    PLACEMENTS,
)

CLASSIC_MODES = ("place", "move", "both", "place_then_move", "tempo")
CLASSIC_WINS = ("line", "group", "majority", "connect", "expr", "goal", "territory")
PIECE_WINS = ("royal", "line", "group", "majority", "connect", "expr", "goal", "territory")
GO_WINS = ("area", "line", "group", "majority")
KOMI_CHOICES = (0.0, 0.5, 1.5, 2.5, 3.5, 5.5, 7.5, 9.5, 12.5)
PATTERN_CAPTURES = ("any", "empty", "capture")
ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
KING = ORTHO + DIAG
KNIGHT = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)
LEAPER_SETS = (KING, KNIGHT, ORTHO, DIAG, ((2, 0), (-2, 0), (0, 2), (0, -2)))
RAYS = (ORTHO, DIAG, KING)
PIECE_ID_POOL = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass
class BoardCtx:
    width: int
    height: int
    blocked: tuple[int, ...]

    @property
    def n_cells(self) -> int:
        return self.width * self.height


def _pick(rng: np.random.Generator, choices):
    return choices[int(rng.integers(len(choices)))]


def _base_of(program: dict[str, Any]) -> dict[str, Any]:
    p = canonical_program(program)
    return {
        "schema": p.get("schema", "autogamer.rule-ir"),
        "version": p.get("version", 2),
        "board": copy.deepcopy(p.get("board") or {}),
        "setup": copy.deepcopy(p.get("setup") or {}),
        "players": copy.deepcopy(p.get("players") or []),
    }


def _board_ctx(p: dict[str, Any]) -> BoardCtx:
    b = p.get("board") or {}
    return BoardCtx(int(b.get("width", 3)), int(b.get("height", 3)), tuple(int(c) for c in b.get("blocked", [])))


def _player_obj(spec: dict[str, Any]) -> ProgramPlayer:
    return ProgramPlayer(
        win_type=str(spec.get("win_type", "line")),
        k=int(spec.get("k", 3)),
        directions=tuple(str(d) for d in spec.get("directions", ())),
        group_diagonal=bool(spec.get("group_diagonal", False)),
        misere=bool(spec.get("misere", False)),
        placement=spec.get("placement", "any"),
        movement=spec.get("movement"),
        capture=spec.get("capture"),
        expr=spec.get("expr"),
        goal_cells=tuple(int(c) for c in (spec.get("goal_cells") or ())),
        goal_mode=str(spec.get("goal_mode", "all")),
    )


def _finish(base: dict[str, Any]) -> dict[str, Any] | None:
    try:
        p = canonical_program(sync_program_modules(base))
    except Exception:
        return None
    if structural_program_errors(p):
        return None
    return p


def _family(program: dict[str, Any]) -> str:
    setup = program.get("setup") or {}
    mode = setup.get("mode", "place")
    if mode == "go":
        return "go"
    if mode == "pieces" or setup.get("pieces"):
        return "pieces"
    return "classic"


def _board_topology(board: dict[str, Any]) -> str:
    return str(board.get("topology", "square") or "square")


def _boundary_terminals(board: dict[str, Any], player: int) -> tuple[list[int], list[int]]:
    w, h = int(board["width"]), int(board["height"])
    blocked = {int(c) for c in board.get("blocked", [])}
    if player == 0:
        src = [x for x in range(w) if x not in blocked]
        tgt = [(h - 1) * w + x for x in range(w) if (h - 1) * w + x not in blocked]
    else:
        src = [y * w for y in range(h) if y * w not in blocked]
        tgt = [y * w + (w - 1) for y in range(h) if y * w + (w - 1) not in blocked]
    return src, tgt


def _grid_graph_edges(w: int, h: int, blocked: set[int], rng: np.random.Generator):
    edges: set[tuple[int, int]] = set()
    open_cells = [c for c in range(w * h) if c not in blocked]
    if len(open_cells) < 4:
        return None
    for c in open_cells:
        x, y = c % w, c // w
        if x + 1 < w and c + 1 not in blocked:
            edges.add((c, c + 1))
        if y + 1 < h and c + w not in blocked:
            edges.add((c, c + w))
    # occasionally add chords to enrich graph adjacency
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 3))):
            a, b = int(_pick(rng, open_cells)), int(_pick(rng, open_cells))
            if a != b:
                edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def _topology_adjust(base: dict[str, Any], target: str, rng: np.random.Generator):
    board = base["board"]
    setup = base["setup"]
    specs = base["players"]
    family = _family(base)
    if target == "square":
        board.pop("topology", None)
        board.pop("edges", None)
        return _finish(base)
    if family == "pieces":
        if target != "hex":
            return None
        board["topology"] = "hex"
        board.pop("edges", None)
        for spec in specs:
            if spec.get("win_type") == "line":
                spec["directions"] = ["h", "d1", "d2"]
                spec["k"] = max(3, min(int(spec.get("k", 3)), 4))
            for po in spec.get("phase_objectives") or []:
                if isinstance(po, dict) and po.get("win_type") == "line":
                    po["directions"] = ["h", "d1", "d2"]
                    po["k"] = max(3, min(int(po.get("k", 3)), 4))
        return _finish(base)
    if setup.get("initial", "none") != "none" and target != "graph":
        return None
    board["topology"] = target
    if target != "graph":
        board.pop("edges", None)
    n = int(board["width"]) * int(board["height"])
    unblocked = n - len(set(int(c) for c in board.get("blocked", [])))
    for pl_idx, spec in enumerate(specs):
        if spec.get("placement") == "gravity":
            spec["placement"] = "any"
        spec["group_diagonal"] = False
        wt = spec.get("win_type")
        if target == "hex":
            if wt == "line":
                dirs = [d for d in (spec.get("directions") or []) if d in HEX_AXES]
                spec["directions"] = sorted(set(dirs)) if dirs else [str(_pick(rng, list(HEX_AXES)))]
        elif target == "graph":
            if wt == "line":
                if unblocked < 3:
                    return None
                spec["win_type"] = "line"
                spec["k"] = max(3, min(int(spec.get("k", 3)), 4, unblocked))
                spec["directions"] = []
            if spec.get("movement") in ("slide", "queen"):
                spec["movement"] = "step"
            if spec.get("capture") in ("custodian", "flip"):
                spec["capture"] = None
            if wt == "connect" and (
                spec.get("connect_from") is None or spec.get("connect_to") is None
            ):
                src, tgt = _boundary_terminals(board, pl_idx)
                if not src or not tgt:
                    return None
                spec["connect_from"] = src
                spec["connect_to"] = tgt
        for po in spec.get("phase_objectives") or []:
            if not isinstance(po, dict):
                continue
            pwt = po.get("win_type")
            if target == "hex" and pwt == "line":
                dirs = [d for d in (po.get("directions") or []) if d in HEX_AXES]
                po["directions"] = sorted(set(dirs)) if dirs else ["h"]
            elif target == "graph" and pwt == "line":
                po["k"] = max(3, min(int(po.get("k", 3)), 4, unblocked))
                po["directions"] = []
            elif target == "graph" and pwt == "connect" and not po.get("connect_from"):
                src, tgt = _boundary_terminals(board, pl_idx)
                if not src or not tgt:
                    return None
                po["connect_from"] = src
                po["connect_to"] = tgt
    if target == "graph":
        w, h = int(board["width"]), int(board["height"])
        blocked = set(int(c) for c in board.get("blocked", []))
        edges = _grid_graph_edges(w, h, blocked, rng)
        if not edges:
            return None
        board["edges"] = [[a, b] for a, b in edges]
    return _finish(base)


def _op_topology(base, rng):
    board = base.get("board") or {}
    current = _board_topology(board)
    if _family(base) == "pieces":
        choices = [t for t in ("square", "hex") if t != current]
        if not choices:
            return None
        return _topology_adjust(base, str(_pick(rng, choices)), rng)
    choices = [t for t in ("square", "hex", "graph", "hex", "graph") if t != current]
    target = _pick(rng, choices)
    return _topology_adjust(base, target, rng)


def _op_graph_edges(base, rng):
    board = base["board"]
    if _board_topology(board) != "graph":
        return None
    w, h = int(board["width"]), int(board["height"])
    blocked = {int(c) for c in board.get("blocked", [])}
    open_cells = [c for c in range(w * h) if c not in blocked]
    edges = {tuple(sorted((int(a), int(b)))) for a, b in (board.get("edges") or [])}
    for _ in range(12):
        cand = set(edges)
        op = int(rng.integers(3))
        if op == 0 and cand:
            e = _pick(rng, sorted(cand))
            cand.remove(e)
        else:
            non_edges = [
                (a, b)
                for i, a in enumerate(open_cells)
                for b in open_cells[i + 1 :]
                if (a, b) not in cand
            ]
            if not non_edges:
                continue
            cand.add(_pick(rng, non_edges))
        if len(cand) < 1:
            continue
        board["edges"] = [[a, b] for a, b in sorted(cand)]
        finished = _finish(base)
        if finished is not None:
            return finished
    return None


def _op_graph_terminals(base, rng):
    board = base["board"]
    if _board_topology(board) != "graph":
        return None
    specs = base["players"]
    if not any(s.get("win_type") == "connect" for s in specs):
        return None
    n = int(board["width"]) * int(board["height"])
    open_cells = [c for c in range(n) if c not in set(int(x) for x in board.get("blocked", []))]
    if len(open_cells) < 4:
        return None
    for spec in specs:
        if spec.get("win_type") != "connect":
            continue
        for key in ("connect_from", "connect_to"):
            k = int(rng.integers(1, min(3, len(open_cells) // 2) + 1))
            spec[key] = sorted(int(c) for c in rng.choice(open_cells, size=k, replace=False))
    return _finish(base)


def _piece_sane(program: dict[str, Any]) -> bool:
    try:
        from autogamer.engine.game import ONGOING, compile_rules, initial_state, legal_actions, step

        compiled = compile_rules(program)
        st = initial_state(compiled)
        if st.result != ONGOING:
            return False
        acts = legal_actions(compiled, st)
        if not acts:
            return False
        for a in acts:
            if step(compiled, st, a).result == 0:
                return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# board/setup/player base operators
# ---------------------------------------------------------------------------


def _op_resize(base, rng):
    board = base["board"]
    setup = base["setup"]
    dims = [int(board["width"]), int(board["height"])]
    axis = int(rng.integers(2))
    family = _family(base)
    cap = 6 if family == "classic" else 8
    new = dims[axis] + int(_pick(rng, [-1, 1]))
    if not (3 <= new <= cap):
        return None
    dims[axis] = new
    w, h = dims
    max_cells = 36 if family == "classic" else 64
    if w * h > max_cells:
        return None
    n = w * h
    if _board_topology(board) == "graph":
        old_w, old_h = int(board["width"]), int(board["height"])
        old_blocked = {int(c) for c in board.get("blocked", [])}

        def _mapc(c: int):
            x, y = c % old_w, c // old_w
            if x < w and y < h:
                return y * w + x
            return None

        mapped_old = set()
        new_blocked_set = set()
        open_new = set()
        for c in range(old_w * old_h):
            nc = _mapc(c)
            if nc is None:
                continue
            mapped_old.add(nc)
            if c in old_blocked:
                new_blocked_set.add(nc)
            else:
                open_new.add(nc)
        for c in range(n):
            if c not in mapped_old:
                open_new.add(c)
        edges = set()
        for a, b in board.get("edges") or []:
            na, nb = _mapc(int(a)), _mapc(int(b))
            if na is not None and nb is not None and na != nb:
                edges.add((min(na, nb), max(na, nb)))
        for c in open_new:
            x, y = c % w, c // w
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    nb = ny * w + nx
                    if nb in open_new:
                        edges.add((min(c, nb), max(c, nb)))
        board["width"], board["height"] = w, h
        board["blocked"] = sorted(new_blocked_set)
        board["edges"] = [[a, b] for a, b in sorted(edges)]
        hi = 8 * n if family == "go" else 4 * n
        if int(setup.get("max_turns", 2 * n)) < n:
            setup["max_turns"] = min(hi, 2 * n)
        elif int(setup["max_turns"]) > hi:
            setup["max_turns"] = hi
        return _finish(base)
    board["width"], board["height"] = w, h
    blocked = tuple(c for c in board.get("blocked", []) if c < n)[: max(0, min(3, n // 5))]
    board["blocked"] = list(blocked)
    setup["initial_pieces"] = [p for p in setup.get("initial_pieces", []) if int(p[1]) < n]
    hi = 8 * n if family == "go" else 4 * n
    if int(setup.get("max_turns", 2 * n)) < n:
        setup["max_turns"] = min(hi, 2 * n)
    elif int(setup["max_turns"]) > hi:
        setup["max_turns"] = hi
    return _finish(base)


def _op_blocked(base, rng):
    board = base["board"]
    setup = base["setup"]
    w, h = int(board["width"]), int(board["height"])
    n = w * h
    blocked = set(int(c) for c in board.get("blocked", []))
    limit = max(1, min(3, n // 5))
    if blocked and (rng.random() < 0.5 or len(blocked) >= limit):
        blocked.remove(_pick(rng, sorted(blocked)))
    else:
        if len(blocked) >= limit or n - len(blocked) <= 6:
            return None
        occupied = {int(p[1]) for p in setup.get("initial_pieces", [])}
        choices = [c for c in range(n) if c not in blocked and c not in occupied]
        if not choices:
            return None
        blocked.add(_pick(rng, choices))
    board["blocked"] = sorted(blocked)
    return _finish(base)


def _op_max_turns(base, rng):
    setup = base["setup"]
    n = int(base["board"]["width"]) * int(base["board"]["height"])
    multipliers = (1, 2, 3, 4, 6, 8) if setup.get("mode") == "go" else (1, 2, 3, 4)
    current = int(setup.get("max_turns", 2 * n))
    choices = [m * n for m in multipliers if m * n != current]
    if not choices:
        return None
    setup["max_turns"] = int(_pick(rng, choices))
    return _finish(base)


def _fix_classic_mode(players, mode):
    for spec in players:
        if mode == "place":
            spec["placement"] = spec.get("placement") or "any"
            spec["movement"] = None
        elif mode == "move":
            spec["placement"] = None
            spec["movement"] = spec.get("movement") or "step"
        else:
            spec["placement"] = spec.get("placement") or "any"
            spec["movement"] = spec.get("movement") or "step"


def _op_mode(base, rng):
    setup = base["setup"]
    if setup.get("mode") == "go" or setup.get("mode") == "pieces":
        return None
    mode = setup.get("mode", "place")
    choices = [m for m in CLASSIC_MODES if m != mode]
    new_mode = _pick(rng, choices)
    setup["mode"] = new_mode
    players = base["players"]
    _fix_classic_mode(players, new_mode)
    if new_mode == "place":
        setup["initial"] = "none"
    elif new_mode == "move":
        setup["pie_rule"] = False
        if setup.get("initial", "none") == "none":
            setup["initial"] = "checker"
    elif new_mode == "tempo":
        if setup.get("phases") or int(setup.get("action_points", 1) or 1) > 1:
            return None
        setup["pie_rule"] = False
    if setup.get("initial", "none") != "none":
        setup["pie_rule"] = False
    return _finish(base)


def _goal_fields(ctx: BoardCtx, rng: np.random.Generator, occupied: set[int] | None = None) -> dict[str, Any] | None:
    occupied = occupied or set()
    free = [
        c for c in range(ctx.n_cells)
        if c not in occupied and c not in set(ctx.blocked)
    ]
    if not free:
        return None
    mode = _pick(rng, ("all", "any", "at_least"))
    max_cells = min(4, len(free))
    if mode == "at_least":
        cnt = int(rng.integers(2, max_cells + 1)) if max_cells >= 2 else 1
    else:
        cnt = int(rng.integers(1, min(3, max_cells) + 1))
    cells = sorted(int(c) for c in rng.choice(free, size=cnt, replace=False))
    k = int(rng.integers(1, cnt + 1)) if mode == "at_least" else 0
    return {
        "win_type": "goal",
        "k": k,
        "directions": [],
        "group_diagonal": False,
        "expr": None,
        "goal_cells": cells,
        "goal_mode": mode,
    }


def _initial_occupied(base: dict[str, Any]) -> set[int]:
    setup = base.get("setup") or {}
    board = base.get("board") or {}
    w, h = int(board.get("width", 3)), int(board.get("height", 3))
    occupied = {int(i[1]) for i in (setup.get("initial_pieces") or [])}
    initial = setup.get("initial", "none")
    if initial == "corners":
        occupied.update({0, w * h - 1})
    elif initial == "checker":
        for c in range(w * h):
            x, y = c % w, c // w
            if (x + y) % 2 == 0:
                occupied.add(c)
    return occupied


def _clear_goal(spec: dict[str, Any]) -> None:
    spec.pop("goal_cells", None)
    spec.pop("goal_mode", None)


def _random_regions(ctx: BoardCtx, rng: np.random.Generator) -> list[list[int]]:
    free = [c for c in range(ctx.n_cells) if c not in set(ctx.blocked)]
    if not free:
        return []
    rng.shuffle(free)
    n_regions = int(rng.integers(1, min(4, len(free)) + 1))
    regions: list[list[int]] = []
    pos = 0
    for ri in range(n_regions):
        remaining_regions = n_regions - ri
        remaining_cells = len(free) - pos
        if remaining_cells <= 0:
            break
        max_size = min(4, remaining_cells - (remaining_regions - 1))
        if max_size < 1:
            break
        size = int(rng.integers(1, max_size + 1))
        regions.append(sorted(int(c) for c in free[pos : pos + size]))
        pos += size
    return sorted(regions)


def _ensure_regions(base: dict[str, Any], rng: np.random.Generator) -> bool:
    setup = base.get("setup") or {}
    if setup.get("regions"):
        return True
    regions = _random_regions(_board_ctx(base), rng)
    if not regions:
        return False
    base["setup"]["regions"] = regions
    return True


def _op_win_type(base, rng):
    setup = base["setup"]
    mode = setup.get("mode", "place")
    family = _family(base)
    if family == "go":
        return None
    wins = PIECE_WINS if mode == "pieces" else CLASSIC_WINS
    current = base["players"][0].get("win_type", "line")
    choices = [w for w in wins if w != current]
    wt = _pick(rng, choices)
    ctx = _board_ctx(base)
    for spec in base["players"]:
        if wt == "line":
            spec.update(
                win_type="line",
                k=max(3, min(int(spec.get("k", 3)), max(ctx.width, ctx.height))),
                directions=list(DIRECTIONS),
                group_diagonal=False,
                expr=None,
            )
        elif wt == "group":
            spec.update(
                win_type="group",
                k=max(3, min(int(spec.get("k", 3)), max(3, ctx.n_cells - len(ctx.blocked)))),
                directions=[],
                group_diagonal=bool(rng.integers(2)),
                expr=None,
            )
        elif wt == "majority":
            spec.update(win_type="majority", k=0, directions=[], group_diagonal=False, expr=None)
        elif wt == "connect":
            spec.update(
                win_type="connect", k=0, directions=[], group_diagonal=False, misere=False, expr=None
            )
        elif wt == "expr":
            pobj = _player_obj(spec)
            expr = objective_expr_from_spec(pobj, ctx, rng)
            if rng.random() < 0.5:
                expr = combine_exprs(expr, random_objective_expr(ctx, rng), rng)
            spec.update(
                win_type="expr", k=0, directions=[], group_diagonal=False, misere=False, expr=expr
            )
            _clear_goal(spec)
        elif wt == "goal":
            gf = _goal_fields(ctx, rng, _initial_occupied(base))
            if gf is None:
                return None
            spec.update(gf)
        elif wt == "territory":
            if not _ensure_regions(base, rng):
                return None
            spec.update(
                win_type="territory", k=0, directions=[], group_diagonal=False, expr=None
            )
        if wt != "goal":
            _clear_goal(spec)
    if wt == "royal":
        _ensure_royals(base, rng)
    return _finish(base)


def _op_k(base, rng):
    family = _family(base)
    if family == "go":
        return _op_go_objective(base, rng)
    specs = base["players"]
    wt = specs[0].get("win_type")
    if wt not in ("line", "group"):
        return _op_win_type(base, rng)
    ctx = _board_ctx(base)
    hi = max(ctx.width, ctx.height) if wt == "line" else max(3, ctx.n_cells - len(ctx.blocked))
    if wt == "line" and _board_topology(base.get("board") or {}) == "graph":
        hi = min(hi, 4)
    current = int(specs[0].get("k", 3))
    choices = [k for k in range(3, hi + 1) if k != current]
    if not choices:
        return None
    k = int(_pick(rng, choices))
    for spec in specs:
        spec["k"] = k
    return _finish(base)


def _op_directions(base, rng):
    if _family(base) == "go":
        return _op_go_objective(base, rng)
    specs = base["players"]
    if specs[0].get("win_type") != "line":
        return _op_win_type(base, rng)
    topology = _board_topology(base.get("board") or {})
    if topology == "graph":
        return None
    d = _pick(rng, list(HEX_AXES) if topology == "hex" else DIRECTIONS)
    for spec in specs:
        dirs = set(spec.get("directions", []))
        if d in dirs:
            if len(dirs) > 1:
                dirs.remove(d)
        else:
            dirs.add(d)
        spec["directions"] = sorted(dirs)
    return _finish(base)


def _op_group_diagonal(base, rng):
    if _board_topology(base.get("board") or {}) != "square":
        return None
    specs = base["players"]
    if specs[0].get("win_type") != "group":
        return _op_win_type(base, rng)
    val = not bool(specs[0].get("group_diagonal", False))
    for spec in specs:
        spec["group_diagonal"] = val
    return _finish(base)


def _op_misere(base, rng):
    if _family(base) == "go":
        return None
    specs = base["players"]
    wt = specs[0].get("win_type")
    if wt in ("connect", "expr", "royal", "area"):
        return _op_win_type(base, rng)
    val = not bool(specs[0].get("misere", False))
    for spec in specs:
        spec["misere"] = val
    return _finish(base)


def _op_placement(base, rng):
    if _family(base) != "classic":
        return None
    specs = base["players"]
    if all(s.get("placement") is None for s in specs):
        return _op_mode(base, rng)
    current = specs[0].get("placement")
    non_square = _board_topology(base.get("board") or {}) != "square"
    choices = [p for p in PLACEMENTS if p != current and not (non_square and p == "gravity")]
    if not choices:
        return None
    p = _pick(rng, choices)
    for spec in specs:
        if spec.get("placement") is not None:
            spec["placement"] = p
    return _finish(base)


def _op_movement(base, rng):
    if _family(base) != "classic":
        return None
    specs = base["players"]
    if all(s.get("movement") is None for s in specs):
        return _op_mode(base, rng)
    current = specs[0].get("movement")
    topology = _board_topology(base.get("board") or {})
    choices = [
        m for m in MOVEMENTS
        if m != current and not (topology == "graph" and m in ("slide", "queen"))
    ]
    if not choices:
        return None
    m = _pick(rng, choices)
    for spec in specs:
        if spec.get("movement") is not None:
            spec["movement"] = m
    return _finish(base)


def _op_capture(base, rng):
    if _family(base) != "classic":
        return None
    specs = base["players"]
    current = specs[0].get("capture")
    topology = _board_topology(base.get("board") or {})
    choices = [
        c for c in (None,) + CAPTURES
        if c != current and not (topology == "graph" and c in ("custodian", "flip"))
    ]
    if not choices:
        return None
    c = _pick(rng, choices)
    for spec in specs:
        spec["capture"] = c
    return _finish(base)


def _op_initial(base, rng):
    if _board_topology(base.get("board") or {}) not in ("square", "graph"):
        return None
    setup = base["setup"]
    if setup.get("mode") == "place":
        return _op_mode(base, rng)
    current = setup.get("initial", "none")
    choices = [i for i in INITIALS if i != current and (i != "none" or setup.get("mode") != "move")]
    if not choices:
        return None
    init = _pick(rng, choices)
    setup["initial"] = init
    if init != "none":
        setup["pie_rule"] = False
    return _finish(base)


def _op_reserve(base, rng):
    family = _family(base)
    if family == "go":
        return None
    setup = base["setup"]
    specs = base["players"]
    has = isinstance(setup.get("reserve"), dict)
    if has:
        res = dict(setup["reserve"])
        action = int(rng.integers(4))
        if action == 0:
            setup.pop("reserve", None)
            return _finish(base)
        if action == 1:
            res["capture_to_reserve"] = not bool(res.get("capture_to_reserve", False))
            setup["reserve"] = res
            return _finish(base)
        counts = list(res.get("initial") or [0, 0])
        while len(counts) < 2:
            counts.append(0)
        if action == 2:
            idx = int(rng.integers(2))
            choices = [v for v in range(0, 5) if v != int(counts[idx])]
            if choices:
                counts[idx] = int(_pick(rng, choices))
            res["initial"] = [int(counts[0]), int(counts[1])]
            setup["reserve"] = res
            return _finish(base)
        setup.pop("reserve", None)
        return _finish(base)
    if family == "pieces":
        pieces = setup.get("pieces") or []
        if not pieces:
            return None
        # Reserve is broadened by clearing the piece-mode conflicts instead of
        # only applying to already-compatible rulesets.
        setup.pop("action_points", None)
        setup["royal_check"] = False
        setup["reserve"] = {
            "initial": [int(rng.integers(1, 3)), int(rng.integers(1, 3))],
            "capture_to_reserve": bool(rng.integers(2)),
            "piece": str(_pick(rng, [str(p.get("id", "")) for p in pieces])),
        }
        return _finish(base)
    topology = _board_topology(base.get("board") or {})
    if topology == "hex":
        # Classic initial setups are not supported on hex, which reserve needs.
        return None
    # Broaden reserve applicability: instead of rejecting a ruleset because of
    # conflicts, clear/normalize the incompatible fields so drop mechanics are
    # reachable from most classic move/both programs.
    setup.pop("action_points", None)
    setup["pie_rule"] = False
    setup.pop("phases", None)
    for spec in specs:
        spec.pop("phase_objectives", None)
        spec["placement"] = None
        if spec.get("movement") is None or (
            topology == "graph" and spec.get("movement") in ("slide", "queen")
        ):
            choices = [
                m
                for m in MOVEMENTS
                if not (topology == "graph" and m in ("slide", "queen"))
            ]
            spec["movement"] = _pick(rng, choices)
        if topology == "graph" and spec.get("capture") in ("custodian", "flip"):
            spec["capture"] = None
    if setup.get("mode") not in ("move", "both"):
        setup["mode"] = "move"
    initial_choice = None
    if setup.get("initial", "none") == "none":
        initial_choice = str(_pick(rng, ("corners", "checker")))
        setup["initial"] = initial_choice
    setup["reserve"] = {
        "initial": [int(rng.integers(1, 4)), int(rng.integers(1, 4))],
        "capture_to_reserve": bool(rng.integers(2)),
    }
    cand = _finish(base)
    if cand is None and initial_choice is not None:
        for alt in ("corners", "checker"):
            if alt == initial_choice:
                continue
            trial = copy.deepcopy(base)
            trial["setup"]["initial"] = alt
            cand = _finish(trial)
            if cand is not None:
                break
    return cand


def _op_chain_capture(base, rng):
    if _family(base) != "classic":
        return None
    setup = base["setup"]
    if setup.get("chain_capture"):
        setup.pop("chain_capture", None)
        return _finish(base)
    specs = base["players"]
    topology = _board_topology(base.get("board") or {})
    # Clear incompatible mechanics and fill in missing prerequisites so chain
    # capture is reachable from most classic rulesets rather than only already
    # move+capture rules.
    setup.pop("action_points", None)
    setup["pie_rule"] = False
    setup.pop("phases", None)
    setup.pop("reserve", None)
    for spec in specs:
        spec.pop("phase_objectives", None)
        spec["placement"] = None
        if spec.get("movement") is None or (
            topology == "graph" and spec.get("movement") in ("slide", "queen")
        ):
            choices = [
                m
                for m in MOVEMENTS
                if not (topology == "graph" and m in ("slide", "queen"))
            ]
            spec["movement"] = _pick(rng, choices)
        if spec.get("capture") is None or (
            topology == "graph" and spec.get("capture") in ("custodian", "flip")
        ):
            choices = [
                c
                for c in CAPTURES
                if not (topology == "graph" and c in ("custodian", "flip"))
            ]
            spec["capture"] = _pick(rng, choices)
    if setup.get("initial", "none") == "none" and topology == "hex":
        # Hex has no classic initial setup; keep placement available in both mode.
        setup["mode"] = "both"
        for spec in specs:
            if spec.get("placement") is None:
                spec["placement"] = "any"
    else:
        if setup.get("mode") not in ("move", "both"):
            setup["mode"] = "move"
        if setup.get("initial", "none") == "none":
            setup["initial"] = str(_pick(rng, ("corners", "checker")))
    setup["chain_capture"] = True
    cand = _finish(base)
    if cand is None and topology != "hex" and setup.get("initial", "none") == "corners":
        trial = copy.deepcopy(base)
        trial["setup"]["initial"] = "checker"
        cand = _finish(trial)
    elif cand is None and topology != "hex" and setup.get("initial", "none") == "checker":
        trial = copy.deepcopy(base)
        trial["setup"]["initial"] = "corners"
        cand = _finish(trial)
    return cand


def _op_pie(base, rng):
    setup = base["setup"]
    if setup.get("pie_rule"):
        setup["pie_rule"] = False
        return _finish(base)
    if _family(base) == "classic" and setup.get("initial") == "none" and setup.get("mode") != "move":
        if base["players"][0].get("placement") is not None:
            setup["pie_rule"] = True
            return _finish(base)
    return None


def _tweak_player_spec(spec: dict[str, Any], base: dict[str, Any], rng: np.random.Generator):
    ctx = _board_ctx(base)
    options = []
    wt = spec.get("win_type")
    if wt == "line":
        options += ["k", "directions", "k"]
    elif wt == "group":
        options += ["k", "group_diagonal"]
    elif wt == "expr":
        options += ["expr", "expr"]
    elif wt == "goal":
        options += ["goal", "goal"]
    if wt not in ("majority", "connect", "expr", "royal", "area"):
        options.append("misere")
    options += ["capture", "placement", "movement"]
    if wt != "expr":
        options.append("expr")
    field = _pick(rng, options)
    out = dict(spec)
    if field == "k":
        hi = max(ctx.width, ctx.height) if wt == "line" else max(3, ctx.n_cells - len(ctx.blocked))
        choices = [k for k in range(3, hi + 1) if k != int(spec.get("k", 3))]
        if not choices:
            return spec
        out["k"] = int(_pick(rng, choices))
    elif field == "directions":
        d = _pick(rng, DIRECTIONS)
        dirs = set(spec.get("directions", []))
        if d in dirs:
            if len(dirs) > 1:
                dirs.remove(d)
        else:
            dirs.add(d)
        out["directions"] = sorted(dirs)
    elif field == "group_diagonal":
        out["group_diagonal"] = not bool(spec.get("group_diagonal", False))
    elif field == "misere":
        out["misere"] = not bool(spec.get("misere", False))
    elif field == "capture":
        choices = [c for c in (None,) + CAPTURES if c != spec.get("capture")]
        out["capture"] = _pick(rng, choices)
    elif field == "placement":
        if spec.get("placement") is None:
            out["placement"] = _pick(rng, PLACEMENTS)
        else:
            out["placement"] = _pick(rng, [p for p in (None,) + PLACEMENTS if p != spec.get("placement")])
    elif field == "movement":
        if spec.get("movement") is None:
            out["movement"] = _pick(rng, MOVEMENTS)
        else:
            out["movement"] = _pick(rng, [m for m in (None,) + MOVEMENTS if m != spec.get("movement")])
    elif field == "goal":
        gf = _goal_fields(ctx, rng, _initial_occupied(base))
        if gf is not None:
            out.update(gf)
    elif field == "expr":
        if wt == "expr" and spec.get("expr") is not None:
            out["expr"] = mutate_objective_expr(spec["expr"], ctx, rng)
        else:
            pobj = _player_obj(spec)
            expr = objective_expr_from_spec(pobj, ctx, rng)
            if rng.random() < 0.45:
                expr = combine_exprs(expr, random_objective_expr(ctx, rng), rng)
            out.update(
                win_type="expr",
                k=0,
                directions=[],
                group_diagonal=False,
                misere=False,
                expr=expr,
            )
    return out


def _op_asymmetric(base, rng):
    specs = base["players"]
    if specs[0] != specs[1] and rng.random() < 0.25:
        if rng.random() < 0.5:
            specs[1] = copy.deepcopy(specs[0])
        else:
            specs[0] = copy.deepcopy(specs[1])
        return _finish(base)
    for _ in range(4):
        idx = int(rng.integers(2))
        cand = _tweak_player_spec(specs[idx], base, rng)
        if cand != specs[idx]:
            specs[idx] = cand
            return _finish(base)
    return None


def _op_objective_expr(base, rng):
    if _family(base) == "go":
        return _op_go_objective(base, rng)
    ctx = _board_ctx(base)
    specs = base["players"]
    symmetric = specs[0] == specs[1]

    def convert(spec: dict[str, Any]) -> dict[str, Any]:
        if spec.get("win_type") == "expr" and spec.get("expr") is not None:
            new_expr = mutate_objective_expr(spec["expr"], ctx, rng)
        else:
            pobj = _player_obj(spec)
            new_expr = objective_expr_from_spec(pobj, ctx, rng)
            if rng.random() < 0.45:
                new_expr = combine_exprs(new_expr, random_objective_expr(ctx, rng), rng)
        out = dict(spec)
        out.update(
            win_type="expr", k=0, directions=[], group_diagonal=False, misere=False, expr=new_expr
        )
        _clear_goal(out)
        return out

    if symmetric:
        c0 = convert(specs[0])
        specs[0] = c0
        specs[1] = copy.deepcopy(c0)
    else:
        specs[0] = convert(specs[0])
        specs[1] = convert(specs[1])
    return _finish(base)


# ---------------------------------------------------------------------------
# Go operators
# ---------------------------------------------------------------------------


def _go_objective_fields(rs: BoardCtx, wt: str, rng: np.random.Generator) -> dict[str, Any]:
    if wt == "line":
        hi = max(3, max(rs.width, rs.height))
        k = int(rng.integers(3, hi + 1))
        dirs = [d for d in DIRECTIONS if rng.random() < 0.65] or [DIRECTIONS[int(rng.integers(4))]]
        return {
            "win_type": "line",
            "k": k,
            "directions": sorted(set(dirs)),
            "group_diagonal": False,
            "misere": False,
            "placement": None,
            "movement": None,
            "capture": None,
        }
    if wt == "group":
        unblocked = rs.n_cells - len(rs.blocked)
        hi = max(3, min(unblocked, 6))
        k = int(rng.integers(3, hi + 1)) if hi >= 3 else 3
        return {
            "win_type": "group",
            "k": k,
            "directions": [],
            "group_diagonal": bool(rng.integers(2)),
            "misere": False,
            "placement": None,
            "movement": None,
            "capture": None,
        }
    if wt == "majority":
        return {
            "win_type": "majority",
            "k": 0,
            "directions": [],
            "group_diagonal": False,
            "misere": False,
            "placement": None,
            "movement": None,
            "capture": None,
        }
    return {
        "win_type": "area",
        "k": 0,
        "directions": [],
        "group_diagonal": False,
        "misere": False,
        "placement": None,
        "movement": None,
        "capture": None,
    }


def _op_go_objective(base, rng):
    if _family(base) != "go":
        return None
    specs = base["players"]
    current = specs[0].get("win_type", "area")
    wt = _pick(rng, [w for w in GO_WINS if w != current])
    fields = _go_objective_fields(_board_ctx(base), wt, rng)
    for spec in specs:
        spec.update(fields)
    return _finish(base)


def _op_go_komi(base, rng):
    setup = base["setup"]
    current = float(setup.get("komi", 0.0))
    setup["komi"] = float(_pick(rng, [k for k in KOMI_CHOICES if k != current]))
    return _finish(base)


def _op_go_ko(base, rng):
    setup = base["setup"]
    setup["ko_rule"] = _pick(rng, [k for k in KO_RULES if k != setup.get("ko_rule", "simple")])
    return _finish(base)


def _op_go_suicide(base, rng):
    setup = base["setup"]
    setup["allow_suicide"] = not bool(setup.get("allow_suicide", False))
    return _finish(base)


def _op_go_passes(base, rng):
    setup = base["setup"]
    setup["passes_to_end"] = int(
        _pick(rng, [p for p in (1, 2, 3, 4) if p != int(setup.get("passes_to_end", 2))])
    )
    return _finish(base)


# ---------------------------------------------------------------------------
# Piece operators
# ---------------------------------------------------------------------------


def _pattern_is_straight(pat: dict[str, Any]) -> bool:
    for dx, dy in list(pat.get("steps") or []) + list(pat.get("rays") or []):
        ddx, ddy = int(dx), int(dy)
        if not (ddx == 0 or ddy == 0 or abs(ddx) == abs(ddy)):
            return False
    return True


def _random_pattern(rng):
    if rng.random() < 0.55:
        steps = sorted(set(_pick(rng, LEAPER_SETS)))
        pat = {
            "steps": [list(s) for s in steps],
            "rays": [],
            "max_range": None,
            "capture": _pick(rng, ("any", "any", "any", "empty", "capture")),
            "relative": bool(rng.random() < 0.15),
        }
    else:
        rays = sorted(set(_pick(rng, RAYS)))
        max_range = None if rng.random() < 0.65 else int(rng.integers(1, 5))
        pat = {
            "steps": [],
            "rays": [list(r) for r in rays],
            "max_range": max_range,
            "capture": _pick(rng, ("any", "any", "any", "empty", "capture")),
            "relative": bool(rng.random() < 0.15),
        }
    if (
        pat.get("capture", "any") != "empty"
        and _pattern_is_straight(pat)
        and rng.random() < 0.12
    ):
        pat["displacement"] = _pick(rng, ("push", "swap"))
    return pat


def _random_piece_def(rng, pid, royal=False):
    count = 1 if royal else int(rng.integers(1, 4))
    piece = {
        "id": pid,
        "moves": [_random_pattern(rng) for _ in range(count)],
        "royal": bool(royal),
    }
    if rng.random() < 0.12:
        piece["cooldown"] = int(rng.integers(1, 3))
    if rng.random() < 0.10:
        piece["max_uses"] = int(rng.integers(1, 4))
    return piece


def _tweak_pattern(pat, rng):
    p = copy.deepcopy(pat)
    steps = {tuple(x) for x in p.get("steps", [])}
    rays = {tuple(x) for x in p.get("rays", [])}
    action = int(rng.integers(7))
    if action == 0:
        for _ in range(5):
            v = _pick(rng, KING + KNIGHT)
            if v not in steps:
                steps.add(v)
                break
        if not steps and not rays:
            steps.add((1, 0))
    elif action == 1 and steps:
        steps.remove(_pick(rng, sorted(steps)))
    elif action == 2:
        opts = [v for v in KING if v not in rays]
        if opts:
            rays.add(_pick(rng, opts))
        if not steps and not rays:
            rays.add((1, 0))
    elif action == 3 and rays:
        rays.remove(_pick(rng, sorted(rays)))
    elif action == 4:
        p["capture"] = _pick(rng, [c for c in PATTERN_CAPTURES if c != p.get("capture", "any")] or [p.get("capture", "any")])
    elif action == 5 and rays:
        choices = [r for r in (None, 1, 2, 3, 4, 6) if r != p.get("max_range")]
        p["max_range"] = _pick(rng, choices)
    else:
        p["relative"] = not bool(p.get("relative", False))
    p["steps"] = [list(s) for s in sorted(steps)]
    p["rays"] = [list(r) for r in sorted(rays)]
    if not p["steps"] and not p["rays"]:
        p["steps"] = [[1, 0]]
    if not p["rays"]:
        p["max_range"] = None
    return p


def _ensure_royals(base, rng):
    setup = base["setup"]
    pieces = setup.setdefault("pieces", [])
    initial = setup.setdefault("initial_pieces", [])
    royal_ids = {str(p.get("id")) for p in pieces if p.get("royal")}
    if not royal_ids:
        ids = {str(p.get("id")) for p in pieces}
        avail = [c for c in PIECE_ID_POOL if c not in ids]
        if not avail:
            return
        king = avail[0]
        pieces.append(
            {"id": king, "moves": [{"steps": [list(s) for s in sorted(KING)], "rays": [], "max_range": None, "capture": "any", "relative": False}], "royal": True}
        )
        royal_ids = {king}
        king_id = king
    else:
        king_id = sorted(royal_ids)[0]
    occupied = {int(item[1]) for item in initial}
    n = int(base["board"]["width"]) * int(base["board"]["height"])
    blocked = set(int(c) for c in base["board"].get("blocked", []))
    for pl in (0, 1):
        if any(int(i[0]) == pl and str(i[2]) in royal_ids for i in initial):
            continue
        free = [c for c in range(n) if c not in blocked and c not in occupied]
        if not free:
            return
        cell = int(_pick(rng, free))
        occupied.add(cell)
        initial.append([pl, cell, king_id])


def _op_piece_objective(base, rng):
    if _family(base) != "pieces":
        return None
    specs = base["players"]
    current = specs[0].get("win_type", "royal")
    wt = _pick(rng, [w for w in PIECE_WINS if w != current])
    ctx = _board_ctx(base)
    for spec in specs:
        if wt == "expr":
            pobj = _player_obj(spec)
            expr = objective_expr_from_spec(pobj, ctx, rng)
            if rng.random() < 0.45:
                expr = combine_exprs(expr, random_objective_expr(ctx, rng), rng)
            spec.update(
                win_type="expr", k=0, directions=[], group_diagonal=False, misere=False, expr=expr
            )
        elif wt == "line":
            spec.update(
                win_type="line",
                k=max(3, min(int(spec.get("k", 3)), max(ctx.width, ctx.height))),
                directions=list(DIRECTIONS),
                group_diagonal=False,
                expr=None,
            )
        elif wt == "group":
            spec.update(
                win_type="group",
                k=max(3, min(int(spec.get("k", 3)), max(3, ctx.n_cells - len(ctx.blocked)))),
                directions=[],
                group_diagonal=bool(rng.integers(2)),
                expr=None,
            )
        elif wt == "majority":
            spec.update(win_type="majority", k=0, directions=[], group_diagonal=False, expr=None)
        elif wt == "connect":
            spec.update(
                win_type="connect", k=0, directions=[], group_diagonal=False, misere=False, expr=None
            )
        elif wt == "goal":
            gf = _goal_fields(ctx, rng, _initial_occupied(base))
            if gf is None:
                return None
            spec.update(gf)
        elif wt == "territory":
            if not _ensure_regions(base, rng):
                return None
            spec.update(
                win_type="territory", k=0, directions=[], group_diagonal=False, expr=None
            )
        elif wt == "royal":
            spec.update(win_type="royal", k=0, directions=[], group_diagonal=False, misere=False, expr=None)
        if wt != "goal":
            _clear_goal(spec)
    if wt == "royal":
        _ensure_royals(base, rng)
    return _finish(base)


def _op_piece_moves(base, rng):
    if _family(base) != "pieces":
        return None
    pieces = base["setup"].get("pieces", [])
    if not pieces:
        return None
    idx = int(rng.integers(len(pieces)))
    piece = pieces[idx]
    moves = list(piece.get("moves", []))
    action = int(rng.integers(5))
    if action == 0 and len(moves) < 4:
        moves.append(_random_pattern(rng))
    elif action == 1 and len(moves) > 1:
        moves.pop(int(rng.integers(len(moves))))
    elif action == 2 and moves:
        j = int(rng.integers(len(moves)))
        moves[j] = _tweak_pattern(moves[j], rng)
    elif action == 3:
        royal_count = sum(1 for p in pieces if p.get("royal"))
        if not piece.get("royal") or royal_count > 1:
            piece["royal"] = not bool(piece.get("royal"))
            return _finish(base)
    else:
        moves = [_random_pattern(rng) for _ in range(int(rng.integers(1, 4)))]
    if not moves:
        moves = [_random_pattern(rng)]
    piece["moves"] = moves
    return _finish(base)


def _objective_fields_of_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out = {
        "win_type": spec.get("win_type", "line"),
        "k": int(spec.get("k", 0) or 0),
        "directions": list(spec.get("directions") or []),
        "group_diagonal": bool(spec.get("group_diagonal", False)),
        "misere": bool(spec.get("misere", False)),
        "expr": copy.deepcopy(spec.get("expr")),
    }
    if spec.get("goal_cells") is not None:
        out["goal_cells"] = list(spec.get("goal_cells") or [])
        out["goal_mode"] = str(spec.get("goal_mode", "all"))
    return out


def _random_advance(ctx: BoardCtx, rng: np.random.Generator) -> dict[str, Any]:
    kind = int(rng.integers(3))
    if kind == 0:
        n = int(rng.integers(2, 11))
        return {"after_plies": n}
    if kind == 1:
        return {"on_capture": True}
    n = int(rng.integers(2, 13))
    return {"when": call("ge", var("ply"), const(n))}


def _phase_objective_variant(
    base: dict[str, Any],
    obj: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    ctx = _board_ctx(base)
    occupied = _initial_occupied(base)
    wt = str(obj.get("win_type", "line"))
    choices = [w for w in ("line", "group", "connect", "goal", "expr", "royal") if w != wt]
    if not choices:
        return None
    nwt = _pick(rng, choices)
    if nwt == "line":
        hi = max(3, max(ctx.width, ctx.height))
        k = int(rng.integers(3, hi + 1))
        dirs = sorted({_pick(rng, DIRECTIONS) for _ in range(int(rng.integers(1, len(DIRECTIONS) + 1)))})
        return {
            "win_type": "line",
            "k": k,
            "directions": dirs,
            "group_diagonal": False,
            "misere": False,
            "expr": None,
        }
    if nwt == "group":
        unblocked = max(3, ctx.n_cells - len(ctx.blocked))
        k = int(rng.integers(3, min(6, unblocked) + 1)) if unblocked >= 3 else 3
        return {
            "win_type": "group",
            "k": k,
            "directions": [],
            "group_diagonal": bool(rng.integers(2)),
            "misere": False,
            "expr": None,
        }
    if nwt == "connect":
        return {
            "win_type": "connect",
            "k": 0,
            "directions": [],
            "group_diagonal": False,
            "misere": False,
            "expr": None,
        }
    if nwt == "goal":
        gf = _goal_fields(ctx, rng, occupied)
        if gf is None:
            return None
        return gf
    if nwt == "expr":
        return {
            "win_type": "expr",
            "k": 0,
            "directions": [],
            "group_diagonal": False,
            "misere": False,
            "expr": random_objective_expr(ctx, rng),
        }
    # royal phase objective
    return {
        "win_type": "royal",
        "k": 0,
        "directions": [],
        "group_diagonal": False,
        "misere": False,
        "expr": None,
    }


def _initial_phase_objective(base: dict[str, Any], spec: dict[str, Any], rng: np.random.Generator) -> dict[str, Any] | None:
    obj = _objective_fields_of_spec(spec)
    if obj.get("win_type") in ("majority", "territory", "area"):
        ctx = _board_ctx(base)
        obj = {
            "win_type": "line",
            "k": max(3, 3),
            "directions": list(DIRECTIONS),
            "group_diagonal": False,
            "misere": False,
            "expr": None,
        }
    if obj.get("win_type") not in ("line", "group", "connect", "goal", "expr", "royal"):
        return None
    return obj


def _op_phases(base, rng):
    family = _family(base)
    if family == "go":
        return None
    setup = base.get("setup") or {}
    ctx = _board_ctx(base)
    phases = setup.get("phases")
    if phases:
        phases = copy.deepcopy(phases)
        po_by_spec = [list(spec.get("phase_objectives") or []) for spec in base["players"]]
        if any(len(po) != len(phases) for po in po_by_spec):
            return None
        roll = int(rng.integers(100))
        if roll < 15:
            base["setup"].pop("phases", None)
            for spec in base["players"]:
                spec.pop("phase_objectives", None)
            return _finish(base)
        if roll < 35 and len(phases) < 4:
            new_objs = []
            for pi, spec in enumerate(base["players"]):
                last = po_by_spec[pi][-1] if po_by_spec[pi] else None
                if not isinstance(last, dict):
                    return None
                variant = _phase_objective_variant(base, last, rng)
                if variant is None:
                    return None
                new_objs.append(variant)
            phases[-1] = {"advance": _random_advance(ctx, rng)}
            phases.append({})
            for pi, spec in enumerate(base["players"]):
                po_by_spec[pi].append(new_objs[pi])
                spec["phase_objectives"] = po_by_spec[pi]
            base["setup"]["phases"] = phases
            return _finish(base)
        if roll < 47 and len(phases) > 2:
            idx = len(phases) - 1 if rng.random() < 0.7 else int(rng.integers(1, len(phases) - 1))
            phases.pop(idx)
            phases[-1] = {}
            for pi, spec in enumerate(base["players"]):
                po_by_spec[pi].pop(idx)
                spec["phase_objectives"] = po_by_spec[pi]
            base["setup"]["phases"] = phases
            return _finish(base)
        if roll < 82:
            # mutate a non-final advance condition
            adv_indices = list(range(len(phases) - 1))
            pi = _pick(rng, adv_indices)
            phases[pi] = {"advance": _random_advance(ctx, rng)}
            base["setup"]["phases"] = phases
            return _finish(base)
        # mutate a phase objective (symmetric or one player)
        pidx = int(rng.integers(len(phases)))
        targets = [0, 1] if rng.random() < 0.5 else [int(rng.integers(2))]
        for pi in targets:
            po = po_by_spec[pi]
            if pidx >= len(po) or not isinstance(po[pidx], dict):
                return None
            variant = _phase_objective_variant(base, po[pidx], rng)
            if variant is None:
                return None
            po[pidx] = variant
            base["players"][pi]["phase_objectives"] = po
        return _finish(base)
    # create a new phase schedule (2 or 3 phases)
    n_phases = int(rng.integers(2, 4))
    all_objs: list[list[dict[str, Any]]] = []
    for spec in base["players"]:
        base_obj = _initial_phase_objective(base, spec, rng)
        if base_obj is None:
            return None
        objs = [base_obj]
        for _ in range(1, n_phases):
            variant = _phase_objective_variant(base, objs[-1], rng)
            if variant is None:
                return None
            objs.append(variant)
        all_objs.append(objs)
    base["setup"]["phases"] = [
        {"advance": _random_advance(ctx, rng)} for _ in range(n_phases - 1)
    ] + [{}]
    for pi, spec in enumerate(base["players"]):
        spec["phase_objectives"] = all_objs[pi]
    return _finish(base)


def _op_action_points(base, rng):
    setup = base.get("setup") or {}
    mode = str(setup.get("mode", "place"))
    if mode in ("go", "place_then_move", "tempo"):
        return None
    if mode not in ("place", "move", "both", "pieces"):
        return None
    current = int(setup.get("action_points", 1) or 1)
    if current > 1 and rng.random() < 0.25:
        base["setup"].pop("action_points", None)
        return _finish(base)
    choices = [v for v in (2, 3, 4) if v != current]
    if not choices:
        return None
    base["setup"]["action_points"] = int(_pick(rng, choices))
    base["setup"]["pie_rule"] = False
    return _finish(base)


def _op_goal(base, rng):
    specs = base.get("players") or []
    goal_indices = [i for i, s in enumerate(specs) if s.get("win_type") == "goal"]
    if not goal_indices:
        return None
    ctx = _board_ctx(base)
    blocked = set(ctx.blocked)
    occupied = _initial_occupied(base)
    indices = list(goal_indices) if (rng.random() < 0.5 or len(goal_indices) == 1) else [_pick(rng, goal_indices)]
    action = int(rng.integers(5))
    for idx in indices:
        spec = specs[idx]
        cells = sorted({int(c) for c in (spec.get("goal_cells") or [])})
        mode = str(spec.get("goal_mode", "all"))
        k = int(spec.get("k", 0) or 0)
        free = [
            c for c in range(ctx.n_cells)
            if c not in blocked and c not in occupied and c not in cells
        ]
        if action == 0:
            if not free or len(cells) >= 4:
                return None
            cells.append(int(_pick(rng, free)))
        elif action == 1:
            if len(cells) <= 1:
                return None
            removable = list(cells)
            if mode == "at_least" and k >= len(cells):
                removable = cells[:-1] if rng.random() < 0.5 else cells[1:]
            if not removable:
                return None
            cells.remove(int(_pick(rng, removable)))
        elif action == 2:
            mode = _pick(rng, [m for m in ("all", "any", "at_least") if m != mode])
            k = int(rng.integers(1, len(cells) + 1)) if mode == "at_least" else 0
        elif action == 3:
            if len(cells) < 2:
                mode = "all"
                k = 0
            else:
                mode = "at_least"
                k = int(rng.integers(1, len(cells) + 1))
        else:
            if not cells or not free:
                return None
            old = int(_pick(rng, cells))
            new = int(_pick(rng, free))
            cells.remove(old)
            cells.append(new)
        cells = sorted(set(cells))
        if mode == "at_least":
            k = max(1, min(len(cells), k or 1))
        else:
            k = 0
        spec["goal_cells"] = cells
        spec["goal_mode"] = mode
        spec["k"] = k
    return _finish(base)


def _op_macro_classic(base, rng):
    if _family(base) != "classic":
        return None
    cand = copy.deepcopy(base)
    pool = [_op_action_points, _op_phases, _op_win_type, _op_objective_expr, _op_asymmetric]
    picked = list(rng.choice(len(pool), size=int(rng.integers(2, 4)), replace=False))
    changed = False
    for i in picked:
        nxt = pool[int(i)](copy.deepcopy(cand), rng)
        if nxt is not None:
            cand = nxt
            changed = True
    if not changed:
        return None
    return _finish(cand) if _family(cand) == "classic" else cand


def _op_macro_pieces(base, rng):
    if _family(base) != "pieces":
        return None
    cand = copy.deepcopy(base)
    pool = [
        _op_action_points,
        _op_promotion,
        _op_displacement,
        _op_piece_resources,
        _op_phases,
        _op_piece_objective,
        _op_goal,
    ]
    picked = list(rng.choice(len(pool), size=int(rng.integers(2, 4)), replace=False))
    changed = False
    for i in picked:
        nxt = pool[int(i)](copy.deepcopy(cand), rng)
        if nxt is not None:
            cand = nxt
            changed = True
    if not changed:
        return None
    return _finish(cand) if _family(cand) == "pieces" else cand


def _op_promotion(base, rng):
    if _family(base) != "pieces":
        return None
    pieces = base["setup"].get("pieces", [])
    non_royal = [p for p in pieces if not p.get("royal")]
    if len(non_royal) < 2:
        return None
    existing = [p for p in pieces if p.get("promotes_to")]
    if existing and rng.random() < 0.25:
        p = _pick(rng, existing)
        p.pop("promotes_to", None)
        p.pop("promotion_cells", None)
        return _finish(base)
    if existing and rng.random() < 0.65:
        p = _pick(rng, existing)
    else:
        candidates = [p for p in non_royal if not p.get("promotes_to")]
        if not candidates:
            return None
        p = _pick(rng, candidates)
    targets = [q for q in pieces if q is not p and not q.get("royal") and q.get("id") != p.get("id")]
    if not targets:
        return None
    p["promotes_to"] = str(_pick(rng, targets).get("id"))
    if rng.random() < 0.2:
        ctx = _board_ctx(base)
        occupied = _initial_occupied(base)
        free = [c for c in range(ctx.n_cells) if c not in occupied and c not in set(ctx.blocked)]
        if len(free) >= 2:
            per_player = []
            for _pl in (0, 1):
                cells = sorted({int(c) for c in rng.choice(free, size=min(2, len(free)), replace=False)})
                per_player.append(cells)
            p["promotion_cells"] = per_player
        else:
            p.pop("promotion_cells", None)
    else:
        p.pop("promotion_cells", None)
    return _finish(base)


def _op_displacement(base, rng):
    if _family(base) != "pieces":
        return None
    pieces = base["setup"].get("pieces", [])
    candidates = []
    for piece in pieces:
        for pat in piece.get("moves", []):
            candidates.append(pat)
    if not candidates:
        return None
    pat = _pick(rng, candidates)
    current = str(pat.get("displacement", "none") or "none")
    choices = ["none", "push", "swap"]
    if current == "none" and pat.get("capture", "any") == "empty":
        return None
    if not _pattern_is_straight(pat):
        choices = ["none"] if current != "none" else []
    choices = [c for c in choices if c != current]
    if not choices:
        return None
    nxt = _pick(rng, choices)
    if nxt == "none":
        pat.pop("displacement", None)
    else:
        pat["displacement"] = nxt
        if pat.get("capture", "any") == "empty":
            pat["capture"] = "any"
    return _finish(base)


def _op_piece_resources(base, rng):
    if _family(base) != "pieces":
        return None
    pieces = base["setup"].get("pieces", [])
    if not pieces:
        return None
    piece = _pick(rng, pieces)
    action = int(rng.integers(4))
    if action == 0:
        if "cooldown" in piece and rng.random() < 0.3:
            piece.pop("cooldown", None)
        else:
            piece["cooldown"] = int(_pick(rng, [v for v in (1, 2, 3) if v != piece.get("cooldown")]))
    elif action == 1:
        if "max_uses" in piece and rng.random() < 0.3:
            piece.pop("max_uses", None)
        else:
            piece["max_uses"] = int(_pick(rng, [v for v in (1, 2, 3, 4, 5) if v != piece.get("max_uses")]))
    elif action == 2:
        if "cooldown" in piece:
            piece.pop("cooldown", None)
        elif "max_uses" in piece:
            piece.pop("max_uses", None)
        else:
            piece["cooldown"] = 1
    else:
        if "cooldown" not in piece and "max_uses" not in piece:
            piece["max_uses"] = int(rng.integers(1, 4))
        else:
            piece["cooldown"] = int(rng.integers(1, 4))
    return _finish(base)


def _op_piece_set(base, rng):
    if _family(base) != "pieces":
        return None
    setup = base["setup"]
    pieces = setup.get("pieces", [])
    ids = {str(p.get("id")) for p in pieces}
    action = int(rng.integers(3))
    if action == 0 and len(pieces) < 8:
        avail = [c for c in PIECE_ID_POOL if c not in ids]
        if avail:
            pieces.append(_random_piece_def(rng, _pick(rng, avail), bool(rng.random() < 0.15)))
            return _finish(base)
        return None
    if action == 1 and len(pieces) > 1:
        removable = [str(p.get("id")) for p in pieces if not p.get("royal")] or [str(pieces[0].get("id"))]
        pid = _pick(rng, removable)
        if (
            sum(1 for p in pieces if p.get("royal") and str(p.get("id")) != pid) == 0
            and base["players"][0].get("win_type") == "royal"
        ):
            return None
        setup["pieces"] = [p for p in pieces if str(p.get("id")) != pid]
        setup["initial_pieces"] = [i for i in setup.get("initial_pieces", []) if str(i[2]) != pid]
        return _finish(base)
    if pieces:
        idx = int(rng.integers(len(pieces)))
        piece = pieces[idx]
        royal_count = sum(1 for p in pieces if p.get("royal"))
        if piece.get("royal") and royal_count <= 1 and base["players"][0].get("win_type") == "royal":
            return None
        piece["royal"] = not bool(piece.get("royal"))
        return _finish(base)
    return None


def _op_piece_layout(base, rng):
    if _family(base) != "pieces":
        return None
    setup = base["setup"]
    pieces = setup.get("pieces", [])
    if not pieces:
        return None
    initial = [list(i) for i in setup.get("initial_pieces", [])]
    occupied = {int(i[1]) for i in initial}
    id_to_piece = {str(p.get("id")): p for p in pieces}
    n = int(base["board"]["width"]) * int(base["board"]["height"])
    blocked = set(int(c) for c in base["board"].get("blocked", []))
    action = int(rng.integers(4))
    win_type = base["players"][0].get("win_type")
    royal_check = bool(setup.get("royal_check"))
    if action == 0 and initial:
        j = int(rng.integers(len(initial)))
        pl, cell, pid = initial[j]
        if (id_to_piece.get(pid, {}).get("royal")) and (win_type == "royal" or royal_check) and sum(
            1 for i in initial if int(i[0]) == int(pl) and id_to_piece.get(str(i[2]), {}).get("royal")
        ) <= 1:
            return None
        free = [c for c in range(n) if c not in blocked and c not in occupied]
        if not free:
            return None
        occupied.discard(cell)
        new_cell = int(_pick(rng, free))
        initial[j] = [pl, new_cell, pid]
    elif action == 1 and len(initial) < n - len(blocked) - 1:
        free = [c for c in range(n) if c not in blocked and c not in occupied]
        if not free:
            return None
        initial.append([int(rng.integers(2)), int(_pick(rng, free)), _pick(rng, [str(p["id"]) for p in pieces])])
    elif action == 2 and len(initial) > 2:
        j = int(rng.integers(len(initial)))
        pl, _cell, pid = initial[j]
        if id_to_piece.get(pid, {}).get("royal") and (win_type == "royal" or royal_check) and sum(
            1 for i in initial if int(i[0]) == int(pl) and id_to_piece.get(str(i[2]), {}).get("royal")
        ) <= 1:
            return None
        initial.pop(j)
    elif initial:
        j = int(rng.integers(len(initial)))
        pl, cell, pid = initial[j]
        choices = [str(p["id"]) for p in pieces if str(p["id"]) != pid]
        if not choices:
            return None
        new_pid = _pick(rng, choices)
        if id_to_piece.get(pid, {}).get("royal") and (win_type == "royal" or royal_check) and not id_to_piece.get(new_pid, {}).get("royal"):
            return None
        initial[j] = [pl, cell, new_pid]
    else:
        return None
    setup["initial_pieces"] = initial
    return _finish(base)


def _op_piece_expr(base, rng):
    if _family(base) != "pieces":
        return None
    ctx = _board_ctx(base)
    specs = base["players"]
    for spec in specs:
        if spec.get("win_type") == "expr" and spec.get("expr") is not None:
            spec["expr"] = mutate_objective_expr(spec["expr"], ctx, rng)
        else:
            spec.update(
                win_type="expr",
                k=0,
                directions=[],
                group_diagonal=False,
                misere=False,
                expr=random_objective_expr(ctx, rng),
            )
            _clear_goal(spec)
    return _finish(base)


# ---------------------------------------------------------------------------
# family conversion
# ---------------------------------------------------------------------------


def _random_classic_base(width, height, blocked, rng):
    n = width * height
    for _ in range(30):
        mode = _pick(rng, CLASSIC_MODES)
        wt = _pick(rng, CLASSIC_WINS)
        ctx = BoardCtx(width, height, tuple(blocked))
        init_fields = {} if wt == "expr" else None
        k = 0 if wt in ("majority", "connect", "expr", "goal", "territory") else int(rng.integers(3, max(4, max(width, height) + 1)))
        spec: dict[str, Any] = {
            "win_type": wt,
            "k": k,
            "directions": list(DIRECTIONS) if wt == "line" else [],
            "group_diagonal": bool(rng.integers(2)) if wt == "group" else False,
            "misere": (
                bool(rng.random() < 0.15)
                if wt == "majority"
                else (False if wt in ("connect", "expr") else bool(rng.random() < 0.25))
            ),
            "placement": _pick(rng, PLACEMENTS) if rng.random() < 0.8 else None,
            "movement": _pick(rng, MOVEMENTS) if rng.random() < 0.75 else None,
            "capture": _pick(rng, (None,) + CAPTURES) if rng.random() < 0.45 else None,
        }
        if wt == "expr":
            spec["expr"] = random_objective_expr(ctx, rng)
        elif wt == "goal":
            gf = _goal_fields(ctx, rng, set())
            if gf is None:
                continue
            spec.update(gf)
        elif wt == "territory":
            spec.update(win_type="territory", k=0, directions=[], group_diagonal=False, expr=None)
        initial = _pick(rng, INITIALS) if mode != "place" and rng.random() < 0.4 else "none"
        pie = bool(rng.random() < 0.15)
        if mode == "place":
            spec["movement"] = None
            initial = "none"
        elif mode == "move":
            spec["placement"] = None
            if initial == "none":
                initial = "checker"
        else:
            spec["placement"] = spec.get("placement") or "any"
            spec["movement"] = spec.get("movement") or "step"
        if mode == "tempo":
            pie = False
        if initial != "none":
            pie = False
        if pie and (initial != "none" or mode == "move" or spec.get("placement") is None):
            pie = False
        specs = [copy.deepcopy(spec), copy.deepcopy(spec)]
        if rng.random() < 0.35:
            for _ in range(6):
                cand = _tweak_player_spec(specs[0], {"board": {"width": width, "height": height, "blocked": list(blocked)}, "setup": {"mode": mode}, "players": specs}, rng)
                if cand != specs[0]:
                    specs[1] = cand
                    break
        setup_base = {
            "mode": mode,
            "initial": initial,
            "pie_rule": pie,
            "max_turns": 2 * n if n <= 2 * n else n,
            "repetition_limit": 3,
            "pieces": [],
            "initial_pieces": [],
            "komi": 0.0,
            "ko_rule": "simple",
            "allow_suicide": False,
            "passes_to_end": 2,
            "royal_check": False,
        }
        if wt == "territory":
            regs = _random_regions(ctx, rng)
            if regs:
                setup_base["regions"] = regs
        base = {
            "schema": "autogamer.rule-ir",
            "version": 2,
            "board": {"width": width, "height": height, "blocked": list(blocked)},
            "setup": setup_base,
            "players": specs,
        }
        cand = _finish(base)
        if cand is not None:
            return cand
    return None


def _random_go_base(width, height, blocked, rng):
    n = width * height
    for _ in range(30):
        wt = _pick(rng, ("area", "area", "area", "line", "group", "majority"))
        ctx = BoardCtx(width, height, tuple(blocked))
        fields = _go_objective_fields(ctx, wt, rng)
        base = {
            "schema": "autogamer.rule-ir",
            "version": 2,
            "board": {"width": width, "height": height, "blocked": list(blocked)},
            "setup": {
                "mode": "go",
                "initial": "none",
                "pie_rule": False,
                "max_turns": int(_pick(rng, (2, 3, 4, 6, 8))) * n,
                "repetition_limit": None,
                "pieces": [],
                "initial_pieces": [],
                "komi": float(_pick(rng, KOMI_CHOICES)),
                "ko_rule": _pick(rng, ("simple", "simple", "superko", "none")),
                "allow_suicide": bool(rng.random() < 0.15),
                "passes_to_end": int(_pick(rng, (1, 2, 2, 2, 3))),
                "royal_check": False,
            },
            "players": [dict(fields), dict(fields)],
        }
        cand = _finish(base)
        if cand is not None:
            return cand
    return None


def _random_piece_base(width, height, blocked, rng):
    n = width * height
    for _ in range(40):
        ids = list(PIECE_ID_POOL)
        pieces = []
        wt = _pick(rng, ("royal", "royal", "royal", "line", "line", "group", "majority", "connect", "expr", "goal", "territory"))
        king_id = ids.pop(0)
        pieces.append(_random_piece_def(rng, king_id, royal=True))
        for _ in range(int(rng.integers(2, 6))):
            pieces.append(_random_piece_def(rng, ids.pop(0), royal=False))
        ctx = BoardCtx(width, height, tuple(blocked))
        if wt == "line":
            k = int(rng.integers(3, max(4, max(width, height) + 1)))
            fields = {"win_type": "line", "k": k, "directions": list(DIRECTIONS), "group_diagonal": False, "misere": False, "expr": None}
        elif wt == "group":
            unblocked = n - len(blocked)
            hi = max(3, min(unblocked, 6))
            fields = {"win_type": "group", "k": int(rng.integers(3, hi + 1)) if hi >= 3 else 3, "directions": [], "group_diagonal": bool(rng.integers(2)), "misere": False, "expr": None}
        elif wt == "majority":
            fields = {"win_type": "majority", "k": 0, "directions": [], "group_diagonal": False, "misere": False, "expr": None}
        elif wt == "connect":
            fields = {"win_type": "connect", "k": 0, "directions": [], "group_diagonal": False, "misere": False, "expr": None}
        elif wt == "expr":
            fields = {"win_type": "expr", "k": 0, "directions": [], "group_diagonal": False, "misere": False, "expr": random_objective_expr(ctx, rng)}
        elif wt == "goal":
            gf = _goal_fields(ctx, rng, set())
            if gf is None:
                continue
            fields = gf
        elif wt == "territory":
            fields = {"win_type": "territory", "k": 0, "directions": [], "group_diagonal": False, "misere": False, "expr": None}
        else:
            fields = {"win_type": "royal", "k": 0, "directions": [], "group_diagonal": False, "misere": False, "expr": None}
        spec = dict(fields)
        spec.update({"placement": None, "movement": None, "capture": None})
        occupied: set[int] = set()
        initial: list[list[Any]] = []
        blocked_set = set(blocked)
        for pl in (0, 1):
            free = [c for c in range(n) if c not in blocked_set and c not in occupied]
            if not free:
                break
            cell = int(_pick(rng, free))
            occupied.add(cell)
            initial.append([pl, cell, king_id])
        if len(initial) < 2:
            continue
        if wt == "goal":
            gf = _goal_fields(ctx, rng, {int(i[1]) for i in initial})
            if gf is None:
                continue
            fields = gf
            spec = dict(fields)
            spec.update({"placement": None, "movement": None, "capture": None})
        if len([p for p in pieces if not p.get("royal")]) >= 2 and rng.random() < 0.25:
            non_royal = [p for p in pieces if not p.get("royal")]
            src = _pick(rng, non_royal)
            targets = [q for q in non_royal if q is not src]
            if targets:
                src["promotes_to"] = str(_pick(rng, targets).get("id"))
        extra_types = [str(p["id"]) for p in pieces if not p["royal"]]
        for pl in (0, 1):
            count = int(rng.integers(0, min(5, max(1, (n - len(occupied)) // 4)) + 1))
            for _ in range(count):
                free = [c for c in range(n) if c not in blocked_set and c not in occupied]
                if not free:
                    break
                cell = int(_pick(rng, free))
                occupied.add(cell)
                initial.append([pl, cell, _pick(rng, extra_types)])
        setup_base = {
            "mode": "pieces",
            "initial": "none",
            "pie_rule": False,
            "max_turns": int(_pick(rng, (2, 3, 4))) * n,
            "repetition_limit": None,
            "pieces": pieces,
            "initial_pieces": initial,
            "komi": 0.0,
            "ko_rule": "simple",
            "allow_suicide": False,
            "passes_to_end": 2,
            "royal_check": False,
        }
        if wt == "territory":
            regs = _random_regions(ctx, rng)
            if regs:
                setup_base["regions"] = regs
        base = {
            "schema": "autogamer.rule-ir",
            "version": 2,
            "board": {"width": width, "height": height, "blocked": list(blocked)},
            "setup": setup_base,
            "players": [dict(spec), dict(spec)],
        }
        cand = _finish(base)
        if cand is not None and _piece_sane(cand):
            return cand
    return None


def _op_convert_family(base, rng):
    current = _family(base)
    target = _pick(rng, [f for f in ("classic", "go", "pieces") if f != current])
    w, h = int(base["board"]["width"]), int(base["board"]["height"])
    blocked = list(base["board"].get("blocked", []))
    if target == "classic":
        if w > 6 or h > 6:
            w, h = min(w, 6), min(h, 6)
            blocked = []
        else:
            blocked = [c for c in blocked if c < w * h]
        return _random_classic_base(w, h, blocked, rng)
    if target == "go":
        return _random_go_base(w, h, blocked, rng)
    if _board_topology(base.get("board") or {}) != "square":
        return None
    return _random_piece_base(w, h, blocked, rng)


# ---------------------------------------------------------------------------
# module/expression/scoring/trigger operators
# ---------------------------------------------------------------------------


def _op_regions(base, rng):
    family = _family(base)
    if family == "go":
        return None
    setup = base.get("setup") or {}
    specs = base.get("players") or []
    ctx = _board_ctx(base)
    has_regions = bool(setup.get("regions"))
    has_territory = any(s.get("win_type") == "territory" for s in specs)
    if not has_regions and not has_territory:
        # Broadened applicability: create live regions + territory objectives
        # instead of only mutating already-territory rulesets.
        regions = _random_regions(ctx, rng)
        if not regions:
            return None
        base.setdefault("setup", {})["regions"] = regions
        for spec in specs:
            spec.update(
                win_type="territory",
                k=0,
                directions=[],
                group_diagonal=False,
                misere=False,
                expr=None,
            )
            _clear_goal(spec)
        return _finish(base)
    blocked = set(ctx.blocked)
    regions = [list(r) for r in (setup.get("regions") or [])]
    if not regions:
        regions = _random_regions(ctx, rng)
        if not regions:
            return None
        base["setup"]["regions"] = regions
        return _finish(base)
    occupied_regions = {int(c) for r in regions for c in r}
    free = [c for c in range(ctx.n_cells) if c not in blocked and c not in occupied_regions]
    action = int(rng.integers(4))
    if action == 0 and free:
        ri = int(rng.integers(len(regions)))
        if len(regions[ri]) < 6:
            regions[ri].append(int(_pick(rng, free)))
    elif action == 1:
        non_single = [i for i, r in enumerate(regions) if len(r) > 1]
        if non_single:
            ri = _pick(rng, non_single)
            cell = _pick(rng, regions[ri])
            regions[ri].remove(int(cell))
        elif len(regions) > 1:
            regions.pop(int(rng.integers(len(regions))))
        else:
            return None
    elif action == 2 and len(regions) < 8 and free:
        size = int(rng.integers(1, min(3, len(free)) + 1))
        new_region = [int(c) for c in rng.choice(free, size=size, replace=False)]
        regions.append(new_region)
    else:
        if not regions:
            return None
        ri = int(rng.integers(len(regions)))
        all_cells = [c for c in range(ctx.n_cells) if c not in blocked]
        regions[ri] = [int(_pick(rng, all_cells)) for _ in range(len(regions[ri]))]
    seen: set[int] = set()
    cleaned: list[list[int]] = []
    for region in regions:
        kept = []
        for c in sorted(set(int(x) for x in region)):
            if c not in blocked and c not in seen:
                kept.append(c)
                seen.add(c)
        if kept:
            cleaned.append(kept)
    if not cleaned:
        return None
    base["setup"]["regions"] = sorted(cleaned)
    return _finish(base)


def _op_scoring(program, rng):
    p = canonical_program(program)
    scoring = p.get("scoring") or []
    if not scoring:
        return None
    idx = int(rng.integers(len(scoring)))
    entry = scoring[idx]
    val = entry.get("value")
    if not isinstance(val, dict):
        return None
    if val.get("op") in ("stone_count", "area_score"):
        new_op = "area_score" if val.get("op") == "stone_count" else "stone_count"
        entry["value"] = {"op": new_op, "args": val.get("args", [const(entry.get("player", 0))])}
    elif val.get("op") == "add":
        args = list(val.get("args", []))
        changed = False
        for i, a in enumerate(args):
            if isinstance(a, dict) and a.get("op") == "const" and isinstance(a.get("value"), (int, float)) and not isinstance(a.get("value"), bool):
                args[i] = const(round(float(a["value"]) + float(_pick(rng, (-1.0, -0.5, 0.5, 1.0))), 3))
                changed = True
                break
        if not changed:
            return None
        entry["value"] = {"op": "add", "args": args}
    else:
        return None
    cand = canonical_program(p)
    if structural_program_errors(cand) or not validate_expr(entry["value"]):
        return None
    return cand


def _op_capture_trigger(program, rng):
    p = canonical_program(program)
    if _family(p) != "classic":
        return None
    triggers = p.get("triggers") or []
    capture_triggers = [
        t for t in triggers
        if isinstance(t, dict) and any(
            e.get("effect") in ("replace_destination_piece", "remove_bracketed_run", "flip_bracketed_run")
            for e in t.get("effects", [])
        )
    ]
    if not capture_triggers:
        return None
    t = _pick(rng, capture_triggers)
    effect = t["effects"][0]
    current = effect.get("effect")
    choices = [
        e for e in ("replace_destination_piece", "remove_bracketed_run", "flip_bracketed_run")
        if e != current
    ]
    effect["effect"] = _pick(rng, choices)
    if rng.random() < 0.3:
        t["players"] = [0] if rng.random() < 0.5 else [1]
    else:
        t["players"] = [0, 1]
    cand = canonical_program(p)
    if structural_program_errors(cand):
        return None
    return cand


def _op_check_toggle(base, rng):
    if _family(base) != "pieces":
        return None
    if not any(p.get("royal") for p in base["setup"].get("pieces", [])):
        return None
    base["setup"]["royal_check"] = not bool(base["setup"].get("royal_check", False))
    return _finish(base)


def _operators_for(program):
    family = _family(program)
    base_ops = [
        ("resize", 0.8, _op_resize),
        ("blocked", 0.5, _op_blocked),
        ("max_turns", 0.5, _op_max_turns),
        ("convert_family", 2.0, _op_convert_family),
        ("scoring", 0.5, _op_scoring),
        ("regions", 1.2, _op_regions),
        ("action_points", 0.4, _op_action_points),
        ("phases", 0.5, _op_phases),
        ("goal", 0.6, _op_goal),
        ("capture_trigger", 0.4, _op_capture_trigger),
    ]
    if family != "pieces":
        base_ops.append(("topology", 0.9, _op_topology))
    if _board_topology(program.get("board") or {}) == "graph":
        base_ops += [
            ("graph_edges", 2.5, _op_graph_edges),
            ("graph_terminals", 1.2, _op_graph_terminals),
        ]
    if family == "go":
        base_ops += [
            ("go_objective", 2.0, _op_go_objective),
            ("go_komi", 1.2, _op_go_komi),
            ("go_ko", 1.5, _op_go_ko),
            ("go_suicide", 0.8, _op_go_suicide),
            ("go_passes", 0.9, _op_go_passes),
        ]
    elif family == "pieces":
        base_ops += [
            ("piece_objective", 1.6, _op_piece_objective),
            ("piece_moves", 2.0, _op_piece_moves),
            ("promotion", 1.4, _op_promotion),
            ("displacement", 1.4, _op_displacement),
            ("resources", 1.3, _op_piece_resources),
            ("piece_set", 1.4, _op_piece_set),
            ("piece_layout", 2.0, _op_piece_layout),
            ("objective_expr", 1.0, _op_piece_expr),
            ("asymmetric", 0.6, _op_asymmetric),
            ("check_toggle", 0.8, _op_check_toggle),
            ("reserve", 1.0, _op_reserve),
            ("macro_pieces", 0.35, _op_macro_pieces),
        ]
    else:
        base_ops += [
            ("mode", 0.8, _op_mode),
            ("k", 1.4, _op_k),
            ("directions", 1.3, _op_directions),
            ("win_type", 0.9, _op_win_type),
            ("misere", 0.5, _op_misere),
            ("placement", 0.9, _op_placement),
            ("movement", 0.8, _op_movement),
            ("capture", 0.9, _op_capture),
            ("initial", 0.5, _op_initial),
            ("pie", 0.3, _op_pie),
            ("group_diagonal", 0.4, _op_group_diagonal),
            ("asymmetric", 1.4, _op_asymmetric),
            ("objective_expr", 1.0, _op_objective_expr),
            ("reserve", 1.0, _op_reserve),
            ("chain_capture", 1.0, _op_chain_capture),
            ("check_toggle", 0.0, _op_check_toggle),
            ("macro_classic", 0.35, _op_macro_classic),
        ]
    return [(name, weight, fn) for name, weight, fn in base_ops if weight > 0]


OPERATOR_NAMES: tuple[str, ...] = (
    "resize", "blocked", "max_turns", "convert_family", "scoring", "regions",
    "action_points", "phases", "goal", "capture_trigger", "topology",
    "graph_edges", "graph_terminals",
    "go_objective", "go_komi", "go_ko", "go_suicide", "go_passes",
    "piece_objective", "piece_moves", "promotion", "displacement", "resources",
    "piece_set", "piece_layout", "objective_expr", "asymmetric", "check_toggle",
    "reserve", "macro_pieces",
    "mode", "k", "directions", "win_type", "misere", "placement", "movement",
    "capture", "initial", "pie", "group_diagonal", "chain_capture",
    "macro_classic",
    "module", "crossover", "module_crossover", "seed", "random",
)


def _random_frontier_variant(
    program: dict[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    """Occasionally push a random seed toward an under-explored mechanic."""
    family = _family(program)
    roll = float(rng.random())
    nxt = None
    if family == "classic":
        if roll < 0.12:
            nxt = _op_chain_capture(_base_of(program), rng)
        elif roll < 0.24:
            nxt = _op_reserve(_base_of(program), rng)
        elif roll < 0.42:
            nxt = _op_topology(_base_of(program), rng)
        elif roll < 0.54:
            nxt = _op_regions(_base_of(program), rng)
    elif family == "pieces":
        if roll < 0.12:
            nxt = _op_reserve(_base_of(program), rng)
        elif roll < 0.22:
            nxt = _op_piece_resources(_base_of(program), rng)
    elif family == "go":
        if roll < 0.15:
            nxt = _op_go_objective(_base_of(program), rng)
    if nxt is not None and not structural_program_errors(nxt):
        return nxt
    return program


def random_program(rng: np.random.Generator, max_attempts: int = 40) -> dict[str, Any]:
    """Sample a structurally valid program from any family."""
    for _ in range(max_attempts):
        family = _pick(rng, ("classic", "classic", "go", "pieces"))
        max_dim = 6 if family == "classic" else 7
        for _ in range(20):
            w = int(rng.integers(3, max_dim + 1))
            h = int(rng.integers(3, max_dim + 1))
            if family == "classic" and w * h <= 36:
                break
            if family != "classic" and w * h <= 49:
                break
        else:
            continue
        blocked: list[int] = []
        if rng.random() < 0.2 and w * h > 12:
            choices = list(range(w * h))
            k = int(rng.integers(1, 3))
            blocked = sorted({int(_pick(rng, choices)) for _ in range(k)})
        if family == "classic":
            cand = _random_classic_base(w, h, blocked, rng)
        elif family == "go":
            cand = _random_go_base(w, h, blocked, rng)
        else:
            cand = _random_piece_base(w, h, blocked, rng)
        if cand is not None and not structural_program_errors(cand):
            cand = _random_frontier_variant(cand, rng)
            if not structural_program_errors(cand):
                return cand
    raise RuntimeError("could not sample a valid random program")


def propose_program_crossover(
    parent_a: dict[str, Any],
    parent_b: dict[str, Any],
    rng: np.random.Generator,
    max_attempts: int = 8,
    max_complexity_score: int | None = 12,
) -> dict[str, Any] | None:
    """Recombine compatible base fields from two same-family programs."""
    a = canonical_program(parent_a)
    b = canonical_program(parent_b)
    if _family(a) != _family(b):
        return None
    h_a, h_b = program_hash(a), program_hash(b)
    if h_a == h_b:
        return None
    for _ in range(max(1, int(max_attempts))):
        base = _base_of(a)
        choice = int(rng.integers(5))
        if choice == 0:
            base["players"] = copy.deepcopy(b.get("players") or [])
        elif choice == 1:
            bp = b.get("players") or []
            if len(bp) < 2 or len(base.get("players") or []) < 2:
                continue
            base["players"][1] = copy.deepcopy(bp[1])
        elif choice == 2:
            base["setup"] = copy.deepcopy(b.get("setup") or {})
        elif choice == 3:
            if _family(a) != "pieces":
                continue
            bsetup = b.get("setup") or {}
            base["setup"]["pieces"] = copy.deepcopy(bsetup.get("pieces") or [])
            base["setup"]["initial_pieces"] = copy.deepcopy(
                bsetup.get("initial_pieces") or []
            )
        else:
            bw, bh = int((b.get("board") or {}).get("width", 3)), int((b.get("board") or {}).get("height", 3))
            aw, ah = int((a.get("board") or {}).get("width", 3)), int((a.get("board") or {}).get("height", 3))
            bblocked = (b.get("board") or {}).get("blocked") or []
            base["board"]["blocked"] = sorted(
                int(c) for c in bblocked if 0 <= int(c) < aw * ah
            )
        cand = _finish(base)
        if cand is None:
            continue
        h = program_hash(cand)
        if h in (h_a, h_b):
            continue
        if max_complexity_score is not None and max_complexity_score >= 0:
            if program_complexity(cand)["score"] > max_complexity_score:
                continue
        if structural_program_errors(cand):
            continue
        return cand
    return None


def propose_program_module_crossover(
    parent_a: dict[str, Any],
    parent_b: dict[str, Any],
    rng: np.random.Generator,
    max_attempts: int = 8,
    max_complexity_score: int | None = 12,
) -> dict[str, Any] | None:
    """Exchange a whole derived module (objectives/triggers/scoring/legality)."""
    a = canonical_program(parent_a)
    b = canonical_program(parent_b)
    h_a, h_b = program_hash(a), program_hash(b)
    if h_a == h_b:
        return None
    modules = [
        m
        for m in ("triggers", "scoring", "legality", "objectives")
        if b.get(m)
    ]
    if not modules:
        return None
    same_family = _family(a) == _family(b)
    for _ in range(max(1, int(max_attempts))):
        cand = copy.deepcopy(a)
        module = _pick(rng, modules)
        if module == "objectives" and not same_family:
            continue
        cand[module] = copy.deepcopy(b.get(module) or [])
        try:
            cand = canonical_program(cand)
        except Exception:
            continue
        h = program_hash(cand)
        if h in (h_a, h_b):
            continue
        if max_complexity_score is not None and max_complexity_score >= 0:
            if program_complexity(cand)["score"] > max_complexity_score:
                continue
        if structural_program_errors(cand):
            continue
        if module == "scoring" and not cand.get("scoring"):
            continue
        return cand
    return None


def propose_program_base_mutation(
    program: dict[str, Any],
    rng: np.random.Generator,
    operator_weights: dict[str, float] | None = None,
    n_ops: int | None = None,
    max_complexity_score: int | None = 12,
) -> tuple[dict[str, Any], list[str]] | None:
    """Apply one or more program-native operators, validating the result."""
    p0 = canonical_program(program)
    h0 = program_hash(p0)
    ops = _operators_for(p0)
    weights = np.array(
        [w * max(0.05, min(10.0, float((operator_weights or {}).get(name, 1.0)))) for name, w, _ in ops],
        dtype=float,
    )
    weights /= weights.sum()
    if n_ops is None:
        r = rng.random()
        n_ops = 1 if r < 0.65 else (2 if r < 0.92 else 3)
    for _ in range(40):
        cand = p0
        used: list[str] = []
        ok = True
        for _step in range(n_ops):
            ops_now = _operators_for(cand)
            w_now = np.array(
                [w * max(0.05, min(10.0, float((operator_weights or {}).get(name, 1.0)))) for name, w, _ in ops_now],
                dtype=float,
            )
            w_now /= w_now.sum()
            idx = int(rng.choice(len(ops_now), p=w_now))
            name, _w, fn = ops_now[idx]
            if name in ("scoring", "capture_trigger", "regions"):
                nxt = fn(cand, rng)
            else:
                nxt = fn(_base_of(cand), rng)
            if nxt is None:
                ok = False
                break
            cand = canonical_program(nxt)
            used.append(name)
        if not ok:
            continue
        if program_hash(cand) == h0:
            continue
        if max_complexity_score is not None and max_complexity_score >= 0:
            if program_complexity(cand)["score"] > max_complexity_score:
                continue
        if structural_program_errors(cand):
            continue
        return cand, used
    return None


__all__ = [
    "OPERATOR_NAMES",
    "propose_program_base_mutation",
    "propose_program_crossover",
    "propose_program_module_crossover",
    "random_program",
]
