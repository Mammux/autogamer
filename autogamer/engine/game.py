"""Game engine for two-player rulesets on small rectangular boards.

Boards are two bitboards (one per player) over at most 36 cells.  Action ids are
global per board size:

* ``0 .. N-1``: place on a cell
* ``N .. N + N*N - 1``: move from ``(id - N) // N`` to ``(id - N) % N``
* ``N + N*N``: pie-rule swap (swap ownership of all stones; turn still passes)

Rule programs carry board/setup/player specs, actions, triggers/effects,
objectives, legality, scoring and termination.  ``State.history`` stores the
position keys visited so far (including the initial position) so that
repetition can be detected as a draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from autogamer.rules.geometry import (
    has_connection,
    has_group,
    has_line,
    line_window_masks_wh,
    ortho_neighbors,
    ray_cells,
)
from autogamer.rules.program import (
    ProgramRuntime,
    canonical_program,
    compile_expr_cached,
    mechanics_plan_from_program,
    objective_plan_from_program,
    piece_royal_attacked,
    program_hash,
)
from autogamer.rules.program_modules import program_players

ONGOING = -1
DRAW = 2


def action_space_size(n_cells: int) -> int:
    return n_cells + n_cells * n_cells + 1

_ORTHO_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_KING_DIRS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


@dataclass(frozen=True, slots=True)
class State:
    p0: int
    p1: int
    turn: int
    ply: int
    history: tuple[int, ...]
    result: int = ONGOING  # ONGOING, 0, 1, or DRAW (2)
    # per-piece-type bitboards for piece rulesets (empty for classic games)
    pieces0: tuple[int, ...] = ()
    pieces1: tuple[int, ...] = ()
    # consecutive passes (go mode only)
    passes: int = 0


class CompiledRules:
    __slots__ = (
        "program",
        "setup",
        "w",
        "h",
        "n",
        "blocked_mask",
        "blocked_cells",
        "unblocked_mask",
        "cell_bits",
        "specs",
        "line_masks",
        "win_type",
        "mode",
        "pie_rule",
        "initial",
        "max_turns",
        "repetition_limit",
        "has_movement",
        "ortho_nbrs",
        "king_nbrs",
        "king_nbr_masks",
        "move_tables",
        "capture_rays",
        "swap_action",
        "action_space",
        "piece_mode",
        "piece_ids",
        "piece_royal",
        "feature_channels",
        "piece_leapers",
        "piece_rays",
        "go_mode",
        "ko_rule",
        "komi",
        "allow_suicide",
        "passes_to_end",
        "pass_action",
        "royal_check",
        "mechanics",
        "capture_effect",
        "plan_ko_rule",
        "plan_allow_suicide",
        "plan_passes_to_end",
        "plan_pie_swap",
        "legality_plan",
        "objective_plan",
        "objective_fast",
        "scoring_plan",
        "termination",
        "action_kinds",
        "initial_pieces",
        "pieces",
        "piece_promotions",
    )

    def __init__(self, program: dict[str, Any]):
        program = canonical_program(program)
        self.program = program
        board = program["board"]
        setup = program["setup"]
        self.setup = setup
        self.w = int(board["width"])
        self.h = int(board["height"])
        self.n = self.w * self.h
        n, w, h = self.n, self.w, self.h
        self.blocked_cells = tuple(int(c) for c in board.get("blocked", []))
        self.blocked_mask = 0
        for c in self.blocked_cells:
            self.blocked_mask |= 1 << c
        self.unblocked_mask = ((1 << n) - 1) & ~self.blocked_mask
        self.cell_bits = tuple(1 << c for c in range(n))
        spec0, spec1 = program_players(program)
        self.specs = (spec0, spec1)
        self.line_masks = (
            line_window_masks_wh(w, h, self.blocked_cells, spec0.k, spec0.directions)
            if spec0.win_type == "line"
            else (),
            line_window_masks_wh(w, h, self.blocked_cells, spec1.k, spec1.directions)
            if spec1.win_type == "line"
            else (),
        )
        self.win_type = spec0.win_type
        self.mode = str(setup.get("mode", "place"))
        self.initial = str(setup.get("initial", "none"))
        self.max_turns = int(setup.get("max_turns", 2 * n))
        self.repetition_limit = setup.get("repetition_limit")
        self.piece_mode = self.mode == "pieces"
        self.go_mode = self.mode == "go"
        self.pieces = tuple(setup.get("pieces") or ())
        self.piece_ids = tuple(str(p.get("id", "")) for p in self.pieces)
        self.piece_royal = tuple(bool(p.get("royal")) for p in self.pieces)
        self.piece_promotions: dict[int, tuple[int, tuple[int, int]]] = {}
        if self.piece_mode:
            id_to_idx = {pid: i for i, pid in enumerate(self.piece_ids)}
            far_masks = (
                sum(1 << x for x in range(self.w)),
                sum(1 << ((self.h - 1) * self.w + x) for x in range(self.w)),
            )
            for t, piece in enumerate(self.pieces):
                target_id = piece.get("promotes_to")
                if target_id is None or str(target_id) not in id_to_idx:
                    continue
                pc = piece.get("promotion_cells")
                if isinstance(pc, list) and len(pc) == 2:
                    masks = (
                        sum(1 << int(c) for c in (pc[0] or [])),
                        sum(1 << int(c) for c in (pc[1] or [])),
                    )
                else:
                    masks = far_masks
                self.piece_promotions[t] = (id_to_idx[str(target_id)], masks)
        self.feature_channels = (2 * len(self.pieces) + 3) if self.piece_mode else 5
        self.initial_pieces = tuple(
            (int(item[0]), int(item[1]), str(item[2]))
            for item in (setup.get("initial_pieces") or ())
        )
        self.komi = float(setup.get("komi", 0.0))
        self.mechanics = mechanics_plan_from_program(program)
        self.capture_effect = tuple(self.mechanics["capture_effect"])
        self.plan_ko_rule = self.mechanics["ko_rule"]
        self.plan_allow_suicide = self.mechanics["allow_suicide"]
        self.plan_passes_to_end = self.mechanics["passes_to_end"]
        self.plan_pie_swap = self.mechanics["pie_swap"]
        self.legality_plan = self.mechanics["legality"]
        self.ko_rule = str(setup.get("ko_rule", self.plan_ko_rule))
        self.allow_suicide = bool(setup.get("allow_suicide", self.plan_allow_suicide))
        self.passes_to_end = int(setup.get("passes_to_end", self.plan_passes_to_end))
        self.pie_rule = bool(self.plan_pie_swap)
        self.royal_check = self.piece_mode and any(
            l.get("id") == "royal_safety" for l in self.legality_plan
        )
        self.objective_plan, self.objective_fast = objective_plan_from_program(program)
        self.scoring_plan = []
        for entry in program.get("scoring", []) or []:
            if entry.get("value") is None:
                continue
            self.scoring_plan.append(
                {
                    "id": entry.get("id"),
                    "player": int(entry.get("player", 0)),
                    "code": compile_expr_cached(entry["value"]),
                }
            )
        self.termination = dict(program.get("termination") or {})
        self.action_kinds = {
            str(a.get("kind"))
            for a in (program.get("actions") or [])
            if isinstance(a, dict) and a.get("kind")
        }
        self.has_movement = self.piece_mode or any(
            spec.movement is not None for spec in self.specs
        )

        self.ortho_nbrs = tuple(tuple(ortho_neighbors(c, w, h)) for c in range(n))
        king_nbrs = []
        for c in range(n):
            x, y = c % w, c // w
            nb = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        nb.append(ny * w + nx)
            king_nbrs.append(tuple(nb))
        self.king_nbrs = tuple(king_nbrs)
        kms = []
        for c in range(n):
            m = 0
            for nb in self.king_nbrs[c]:
                m |= 1 << nb
            kms.append(m)
        self.king_nbr_masks = tuple(kms)

        self.move_tables: dict[str, tuple[str, object]] = {}
        for spec in self.specs:
            mv = spec.movement
            if mv is None or mv in self.move_tables:
                continue
            if mv in ("step", "king"):
                nbrs = self.ortho_nbrs if mv == "step" else self.king_nbrs
                self.move_tables[mv] = ("nbrs", nbrs)
            elif mv in ("slide", "queen"):
                dirs = _ORTHO_DIRS if mv == "slide" else _KING_DIRS
                rays = tuple(tuple(ray_cells(c, w, h, list(dirs))) for c in range(n))
                self.move_tables[mv] = ("rays", rays)
            elif mv == "any":
                self.move_tables[mv] = ("any", None)
        self.capture_rays = tuple(
            tuple(ray_cells(c, w, h, list(_ORTHO_DIRS))) for c in range(n)
        )
        self.swap_action = n + n * n
        # Go reuses the spare swap slot as its pass action.
        self.pass_action = self.swap_action if self.go_mode else -1
        self.action_space = action_space_size(n)

        self.piece_leapers: tuple[Any, ...] = ()
        self.piece_rays: tuple[Any, ...] = ()
        if self.piece_mode:
            leapers_players = []
            rays_players = []
            for player in (0, 1):
                leapers_types = []
                rays_types = []
                for piece in self.pieces:
                    leaper_cells = []
                    ray_cells_list = []
                    for src in range(n):
                        x0, y0 = src % w, src // w
                        leaper_map: dict[int, list[bool]] = {}
                        ray_entries = []
                        for pat in piece.get("moves", []):
                            relative = bool(pat.get("relative", False))
                            steps = tuple((int(s[0]), int(s[1])) for s in pat.get("steps", []))
                            rays = tuple((int(r[0]), int(r[1])) for r in pat.get("rays", []))
                            if relative and player == 1:
                                steps = tuple((-dx, -dy) for dx, dy in steps)
                                rays = tuple((-dx, -dy) for dx, dy in rays)
                            cap = str(pat.get("capture", "any"))
                            allow_empty = cap in ("any", "empty")
                            allow_capture = cap in ("any", "capture")
                            max_range = pat.get("max_range")
                            for dx, dy in steps:
                                nx, ny = x0 + dx, y0 + dy
                                if 0 <= nx < w and 0 <= ny < h:
                                    dst = ny * w + nx
                                    if self.blocked_mask & (1 << dst):
                                        continue
                                    entry = leaper_map.setdefault(dst, [False, False])
                                    entry[0] = entry[0] or allow_empty
                                    entry[1] = entry[1] or allow_capture
                            for dx, dy in rays:
                                cells = []
                                nx, ny = x0 + dx, y0 + dy
                                steps_taken = 0
                                while 0 <= nx < w and 0 <= ny < h:
                                    if max_range is not None and steps_taken >= int(max_range):
                                        break
                                    dst = ny * w + nx
                                    if self.blocked_mask & (1 << dst):
                                        break
                                    cells.append(dst)
                                    steps_taken += 1
                                    nx += dx
                                    ny += dy
                                if cells:
                                    ray_entries.append((tuple(cells), allow_empty, allow_capture))
                        leaper_cells.append(
                            tuple(
                                (dst, flags[0], flags[1])
                                for dst, flags in sorted(leaper_map.items())
                            )
                        )
                        ray_cells_list.append(tuple(ray_entries))
                    leapers_types.append(tuple(leaper_cells))
                    rays_types.append(tuple(ray_cells_list))
                leapers_players.append(tuple(leapers_types))
                rays_players.append(tuple(rays_types))
            self.piece_leapers = tuple(leapers_players)
            self.piece_rays = tuple(rays_players)


_COMPILE_CACHE: dict[str, CompiledRules] = {}


def compile_rules(program: dict[str, Any]) -> CompiledRules:
    """Compile a canonical rule program."""
    if not isinstance(program, dict):
        raise TypeError("compile_rules expects a rule program dict")
    prog = canonical_program(program)
    key = program_hash(prog)
    cached = _COMPILE_CACHE.get(key)
    if cached is not None and cached.program == prog:
        return cached
    compiled = CompiledRules(prog)
    if len(_COMPILE_CACHE) > 1024:
        _COMPILE_CACHE.clear()
    _COMPILE_CACHE[key] = compiled
    return compiled


def decode_action(compiled: CompiledRules, action: int) -> tuple[str, int, int]:
    """Return (kind, a, b): place -> (cell), move -> (src, dst), swap."""
    n = compiled.n
    if action < 0 or action >= compiled.action_space:
        raise ValueError(f"action {action} out of range")
    if action < n:
        return "place", action, -1
    if action < compiled.swap_action:
        q = action - n
        return "move", q // n, q % n
    if getattr(compiled, "go_mode", False):
        return "pass", -1, -1
    return "swap", -1, -1


def position_key(compiled: CompiledRules, p0: int, p1: int, turn: int) -> int:
    return p0 | (p1 << compiled.n) | (turn << (2 * compiled.n))


def position_key_state(compiled: CompiledRules, state: State) -> int:
    return position_key(compiled, state.p0, state.p1, state.turn)


def _iter_bits(mask: int):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _expand_king(compiled: CompiledRules, mask: int) -> int:
    out = 0
    for c in _iter_bits(mask):
        out |= compiled.king_nbr_masks[c]
    return out


def _boards(compiled: CompiledRules, state: State) -> tuple[int, int, int, int]:
    """Return (own, opp, occupied, empty_unblocked) for the player to move."""
    if state.turn == 0:
        own, opp = state.p0, state.p1
    else:
        own, opp = state.p1, state.p0
    occupied = state.p0 | state.p1
    empty = compiled.unblocked_mask & ~occupied
    return own, opp, occupied, empty


def _placement_targets(
    compiled: CompiledRules, spec: Any, own: int, opp: int, empty: int, player: int = 0
) -> int:
    p = spec.placement
    if p is None:
        return 0
    replace = compiled.capture_effect[player] == "replacement"
    if p == "any":
        return empty | (opp if replace else 0)
    if p in ("adjacent_own", "adjacent_stones"):
        base = own if p == "adjacent_own" else (own | opp)
        if base == 0:
            allowed = compiled.unblocked_mask
        else:
            allowed = _expand_king(compiled, base) & compiled.unblocked_mask
        return (allowed & empty) | ((allowed & opp) if replace else 0)
    if p == "gravity":
        w, h, blocked = compiled.w, compiled.h, compiled.blocked_mask
        targets = 0
        for x in range(w):
            for y in range(h - 1, -1, -1):
                c = y * w + x
                bit = 1 << c
                if blocked & bit:
                    continue
                if empty & bit:
                    targets |= bit
                    break
        return targets
    return 0


def _placement_actions(
    compiled: CompiledRules, spec: Any, own: int, opp: int, empty: int, player: int = 0
) -> list[int]:
    mask = _placement_targets(compiled, spec, own, opp, empty, player)
    return list(_iter_bits(mask))


def _move_actions(
    compiled: CompiledRules, spec: Any, own: int, opp: int, empty: int, player: int = 0
) -> list[int]:
    mv = spec.movement
    if mv is None or own == 0:
        return []
    kind, table = compiled.move_tables[mv]
    n = compiled.n
    blocked = compiled.blocked_mask
    replace = compiled.capture_effect[player] == "replacement"
    base = n
    tactical = empty | (opp if replace else 0)
    out: list[int] = []
    if kind == "nbrs":
        nbrs = table
        for src in _iter_bits(own):
            for dst in nbrs[src]:
                bit = 1 << dst
                if tactical & bit:
                    out.append(base + src * n + dst)
    elif kind == "rays":
        rays = table
        for src in _iter_bits(own):
            for ray in rays[src]:
                for dst in ray:
                    bit = 1 << dst
                    if blocked & bit:
                        break
                    if own & bit:
                        break
                    if empty & bit:
                        out.append(base + src * n + dst)
                    elif opp & bit:
                        if replace:
                            out.append(base + src * n + dst)
                        break
    elif kind == "any":
        for src in _iter_bits(own):
            dests = tactical & ~(1 << src)
            for dst in _iter_bits(dests):
                out.append(base + src * n + dst)
    return out


def _piece_legal_actions(compiled: CompiledRules, state: State) -> list[int]:
    if "move" not in getattr(compiled, "action_kinds", ()):
        return []
    player = state.turn
    n = compiled.n
    own_pieces = state.pieces0 if player == 0 else state.pieces1
    if player == 0:
        own_board, opp_board = state.p0, state.p1
    else:
        own_board, opp_board = state.p1, state.p0
    occupied = own_board | opp_board
    leapers_p = compiled.piece_leapers[player]
    rays_p = compiled.piece_rays[player]
    acts: list[int] = []
    seen: set[int] = set()
    for t, own in enumerate(own_pieces):
        bits = own
        while bits:
            lsb = bits & -bits
            src = lsb.bit_length() - 1
            bits ^= lsb
            base = n + src * n
            for dst, allow_empty, allow_capture in leapers_p[t][src]:
                bit = 1 << dst
                if occupied & bit:
                    if not (opp_board & bit and allow_capture):
                        continue
                elif not allow_empty:
                    continue
                a = base + dst
                if a not in seen:
                    seen.add(a)
                    acts.append(a)
            for cells, allow_empty, allow_capture in rays_p[t][src]:
                for dst in cells:
                    bit = 1 << dst
                    if occupied & bit:
                        if opp_board & bit and allow_capture:
                            a = base + dst
                            if a not in seen:
                                seen.add(a)
                                acts.append(a)
                        break
                    if allow_empty:
                        a = base + dst
                        if a not in seen:
                            seen.add(a)
                            acts.append(a)
    legality_other = [
        l
        for l in getattr(compiled, "legality_plan", [])
        if l.get("applies_to", "mover") == "mover" and l.get("id") != "royal_safety"
    ]
    if getattr(compiled, "royal_check", False) or legality_other:
        safe: list[int] = []
        for a in acts:
            try:
                np0, np1, _mover, _dst, _royal, npieces0, npieces1 = _apply_piece_move(
                    compiled, state, a
                )
            except ValueError:
                continue
            if compiled.royal_check and piece_royal_attacked(
                compiled, player, npieces0, npieces1
            ):
                continue
            if legality_other:
                runtime = ProgramRuntime(
                    compiled,
                    p0=np0,
                    p1=np1,
                    pieces0=npieces0,
                    pieces1=npieces1,
                    player=player,
                    turn=player,
                    ply=state.ply + 1,
                )
                if any(not bool(runtime.eval_code(l["code"])) for l in legality_other):
                    continue
            safe.append(a)
        return safe
    return acts


def _go_group_liberties(
    compiled: CompiledRules, stones: int, start_cell: int, blocked: int, occupied: int
) -> tuple[int, int]:
    seen = 0
    group = 0
    liberties = 0
    stack = [start_cell]
    while stack:
        cell = stack.pop()
        bit = 1 << cell
        if seen & bit:
            continue
        seen |= bit
        group |= bit
        for nb in compiled.ortho_nbrs[cell]:
            nbit = 1 << nb
            if occupied & nbit:
                if (stones & nbit) and not (seen & nbit):
                    stack.append(nb)
            elif not (blocked & nbit):
                liberties |= nbit
    return group, liberties


def _go_place_result(
    compiled: CompiledRules, state: State, cell: int, check_legal: bool
) -> tuple[int, int] | None:
    n = compiled.n
    if cell < 0 or cell >= n:
        return None
    bit = 1 << cell
    blocked = compiled.blocked_mask
    if (blocked | state.p0 | state.p1) & bit:
        return None
    mover = state.turn
    if mover == 0:
        own, opp = state.p0 | bit, state.p1
    else:
        own, opp = state.p1 | bit, state.p0
    captured = 0
    occupied = own | opp
    for nb in compiled.ortho_nbrs[cell]:
        nbit = 1 << nb
        if (opp & nbit) and not (captured & nbit):
            group, libs = _go_group_liberties(compiled, opp, nb, blocked, occupied)
            if libs == 0:
                opp &= ~group
                captured |= group
    occupied = own | opp
    group, libs = _go_group_liberties(compiled, own, cell, blocked, occupied)
    if libs == 0:
        if not compiled.plan_allow_suicide:
            return None
        own &= ~group
    if mover == 0:
        new_p0, new_p1 = own, opp
    else:
        new_p0, new_p1 = opp, own
    if check_legal:
        next_turn = 1 - mover
        new_key = position_key(compiled, new_p0, new_p1, next_turn)
        if compiled.plan_ko_rule == "simple":
            if len(state.history) >= 2 and new_key == state.history[-2]:
                return None
        elif compiled.plan_ko_rule == "superko":
            if new_key in state.history:
                return None
    return new_p0, new_p1


def _go_legal_actions(compiled: CompiledRules, state: State) -> list[int]:
    if state.result != ONGOING:
        return []
    occupied = compiled.blocked_mask | state.p0 | state.p1
    acts: list[int] = []
    if "place" in getattr(compiled, "action_kinds", ()):
        for cell in range(compiled.n):
            if occupied & (1 << cell):
                continue
            if _go_place_result(compiled, state, cell, True) is not None:
                acts.append(cell)
    if "pass" in getattr(compiled, "action_kinds", ()):
        acts.append(compiled.pass_action)
    return acts


def _go_area_scores(compiled: CompiledRules, p0: int, p1: int) -> tuple[int, int]:
    empty = compiled.unblocked_mask & ~(p0 | p1)
    score0 = p0.bit_count()
    score1 = p1.bit_count()
    remaining = empty
    while remaining:
        lsb = remaining & -remaining
        start = lsb.bit_length() - 1
        stack = [start]
        region = 0
        touches0 = False
        touches1 = False
        while stack:
            cell = stack.pop()
            bit = 1 << cell
            if not (remaining & bit):
                continue
            remaining &= ~bit
            region |= bit
            for nb in compiled.ortho_nbrs[cell]:
                nbit = 1 << nb
                if p0 & nbit:
                    touches0 = True
                elif p1 & nbit:
                    touches1 = True
                elif remaining & nbit:
                    stack.append(nb)
        size = region.bit_count()
        if touches0 and not touches1:
            score0 += size
        elif touches1 and not touches0:
            score1 += size
    return score0, score1


def _go_area_result(compiled: CompiledRules, p0: int, p1: int) -> int:
    s0, s1 = _go_area_scores(compiled, p0, p1)
    score1 = s1 + compiled.komi
    if s0 > score1:
        return 0
    if score1 > s0:
        return 1
    return DRAW


def _go_end_result(compiled: CompiledRules, p0: int, p1: int) -> int:
    """Resolve a Go game ended by passes or the move limit via program scoring."""
    return _score_winner(compiled, p0, p1)


def _compute_actions(compiled: CompiledRules, state: State) -> list[int]:
    if compiled.go_mode:
        return _go_legal_actions(compiled, state)
    if compiled.piece_mode:
        return _piece_legal_actions(compiled, state)
    spec = compiled.specs[state.turn]
    own, opp, occupied, empty = _boards(compiled, state)
    mode = compiled.mode
    kinds = getattr(compiled, "action_kinds", {"place", "move"})
    actions: list[int] = []
    if mode == "place":
        if "place" in kinds:
            actions = _placement_actions(compiled, spec, own, opp, empty, state.turn)
    elif mode == "move":
        if "move" in kinds:
            actions = _move_actions(compiled, spec, own, opp, empty, state.turn)
    elif mode == "both":
        if "place" in kinds and spec.placement is not None:
            actions = _placement_actions(compiled, spec, own, opp, empty, state.turn)
        if "move" in kinds and spec.movement is not None:
            actions += _move_actions(compiled, spec, own, opp, empty, state.turn)
    elif mode == "place_then_move":
        if "place" in kinds and spec.placement is not None:
            actions = _placement_actions(compiled, spec, own, opp, empty, state.turn)
        if not actions and "move" in kinds and spec.movement is not None:
            actions = _move_actions(compiled, spec, own, opp, empty, state.turn)
    if (
        "swap" in kinds
        and compiled.plan_pie_swap
        and state.ply == 1
        and state.turn == 1
        and occupied.bit_count() == 1
    ):
        actions = actions + [compiled.swap_action]
    return actions


def legal_actions(compiled: CompiledRules, state: State) -> list[int]:
    if state.result != ONGOING:
        return []
    return _compute_actions(compiled, state)


def _apply_capture(
    compiled: CompiledRules, own: int, opp: int, dest: int, kind: str
) -> tuple[int, int]:
    """Custodial removal or sandwich flipping around ``dest``."""
    captured = 0
    for ray in compiled.capture_rays[dest]:
        run = 0
        for cell in ray:
            bit = 1 << cell
            if opp & bit:
                run |= bit
            elif own & bit:
                if run:
                    captured |= run
                break
            else:
                break
    if captured == 0:
        return own, opp
    if kind == "custodian":
        return own, opp & ~captured
    # flip
    return own | captured, opp & ~captured


def apply_action(compiled: CompiledRules, state: State, action: int) -> tuple[int, int, int, int]:
    """Apply a legal action; return (p0, p1, mover, dest_cell) without resolving."""
    n = compiled.n
    mover = state.turn
    p0, p1 = state.p0, state.p1
    if action == compiled.swap_action:
        p0, p1 = p1, p0
        return p0, p1, mover, -1
    if state.turn == 0:
        own, opp = p0, p1
    else:
        own, opp = p1, p0
    spec = compiled.specs[mover]
    capture = compiled.capture_effect[mover]
    replace = capture == "replacement"
    if action < n:
        dest = action
        bit = 1 << dest
        if opp & bit and replace:
            opp &= ~bit
        own |= bit
    else:
        q = action - n
        src, dest = q // n, q % n
        sbit = 1 << src
        dbit = 1 << dest
        own &= ~sbit
        if opp & dbit and replace:
            opp &= ~dbit
        own |= dbit
    if capture in ("custodian", "flip"):
        own, opp = _apply_capture(compiled, own, opp, dest, capture)
    if state.turn == 0:
        p0, p1 = own, opp
    else:
        p1, p0 = own, opp
    return p0, p1, mover, dest


def _apply_piece_move(
    compiled: CompiledRules, state: State, action: int
) -> tuple[int, int, int, int, bool, tuple[int, ...], tuple[int, ...]]:
    n = compiled.n
    if action < n or action >= compiled.swap_action:
        raise ValueError("piece rulesets only support move actions")
    q = action - n
    src, dst = q // n, q % n
    mover = state.turn
    pieces0 = list(state.pieces0)
    pieces1 = list(state.pieces1)
    mover_pieces = pieces0 if mover == 0 else pieces1
    opp_pieces = pieces1 if mover == 0 else pieces0
    sbit, dbit = 1 << src, 1 << dst
    piece_type = -1
    for t, bb in enumerate(mover_pieces):
        if bb & sbit:
            piece_type = t
            break
    if piece_type < 0:
        raise ValueError("illegal move source")
    mover_pieces[piece_type] &= ~sbit
    captured_royal = False
    for t, bb in enumerate(opp_pieces):
        if bb & dbit:
            opp_pieces[t] = bb & ~dbit
            captured_royal = bool(compiled.piece_royal[t])
            break
    mover_pieces[piece_type] |= dbit
    promotion = getattr(compiled, "piece_promotions", {}).get(piece_type)
    if promotion is not None:
        target_type, zone_masks = promotion
        if int(zone_masks[mover]) & dbit:
            mover_pieces[piece_type] &= ~dbit
            mover_pieces[target_type] |= dbit
    p0 = 0
    for bb in pieces0:
        p0 |= bb
    p1 = 0
    for bb in pieces1:
        p1 |= bb
    return p0, p1, mover, dst, captured_royal, tuple(pieces0), tuple(pieces1)


def _has_win(
    compiled: CompiledRules,
    board: int,
    player: int,
    pieces0: tuple[int, ...] = (),
    pieces1: tuple[int, ...] = (),
    full_p0: int | None = None,
    full_p1: int | None = None,
) -> bool:
    entries = compiled.objective_plan.get(player, [])
    if not entries:
        return False
    fast = compiled.objective_fast.get(player)
    if len(entries) == 1 and fast is not None and int(fast.get("player", player)) == player:
        kind = fast.get("kind")
        if kind == "line":
            masks = line_window_masks_wh(
                compiled.w,
                compiled.h,
                compiled.blocked_cells,
                int(fast.get("k", 3)),
                tuple(fast.get("directions") or ()),
            )
            return has_line(board, masks)
        if kind == "group":
            return has_group(
                board, int(fast.get("k", 3)), compiled.w, compiled.h, bool(fast.get("diagonal"))
            )
        if kind == "connect":
            w = compiled.w
            # generic edge connection primitive via runtime to honour arbitrary edges
            if fast.get("source") == "top" and fast.get("target") == "bottom" and player == 0:
                return has_connection(board, compiled.w, compiled.h, player)
            if fast.get("source") == "left" and fast.get("target") == "right" and player == 1:
                return has_connection(board, compiled.w, compiled.h, player)
        if kind == "goal":
            cells = tuple(int(c) for c in (fast.get("cells") or ()))
            if not cells:
                return False
            owned = sum(
                1 for cell in cells if int(board) & (1 << cell)
            )
            mode = str(fast.get("mode", "all"))
            if mode == "all":
                return owned == len(cells)
            if mode == "any":
                return owned > 0
            if mode == "at_least":
                return owned >= int(fast.get("k", 1))
            return False
    if full_p0 is not None and full_p1 is not None:
        p0, p1 = full_p0, full_p1
    else:
        p0 = board if player == 0 else 0
        p1 = board if player == 1 else 0
    runtime = ProgramRuntime(
        compiled,
        p0=p0,
        p1=p1,
        pieces0=pieces0,
        pieces1=pieces1,
        player=player,
        turn=player,
    )
    for entry in entries:
        try:
            if bool(runtime.eval_code(entry["code"])):
                return True
        except Exception:
            continue
    return False


def _score_winner(
    compiled: CompiledRules,
    p0: int,
    p1: int,
    pieces0: tuple[int, ...] = (),
    pieces1: tuple[int, ...] = (),
) -> int:
    if compiled.scoring_plan:
        runtime = ProgramRuntime(
            compiled,
            p0=p0,
            p1=p1,
            pieces0=pieces0,
            pieces1=pieces1,
            player=0,
            turn=0,
        )
        values: dict[int, float] = {}
        for entry in compiled.scoring_plan:
            pl = int(entry.get("player", 0))
            val = runtime.eval_code(
                entry["code"],
                {
                    "player": pl,
                    "opponent": 1 - pl,
                    "mover": pl,
                    "turn": pl,
                    "ply": 0,
                },
            )
            values[pl] = float(val)
        s0 = values.get(0, 0.0)
        s1 = values.get(1, 0.0)
        if abs(s0 - s1) < 1e-9:
            return DRAW
        winner = 0 if s0 > s1 else 1
        if compiled.specs[0].misere:
            winner = 1 - winner
        return winner
    c0, c1 = p0.bit_count(), p1.bit_count()
    if c0 == c1:
        return DRAW
    winner = 0 if c0 > c1 else 1
    if compiled.specs[0].misere:
        winner = 1 - winner
    return winner


def _majority_winner(compiled: CompiledRules, p0: int, p1: int) -> int:
    return _score_winner(compiled, p0, p1)


def _make_result(
    compiled: CompiledRules,
    p0: int,
    p1: int,
    next_turn: int,
    ply_new: int,
    history_new: tuple[int, ...],
    mover: int,
    immediate_winner: int | None,
) -> int:
    if immediate_winner is not None:
        return immediate_winner
    term = compiled.termination
    full = (p0 | p1) & compiled.unblocked_mask == compiled.unblocked_mask
    if ply_new >= compiled.max_turns:
        return _score_winner(compiled, p0, p1) if term.get("ply_limit") == "score" else DRAW
    key = position_key(compiled, p0, p1, next_turn)
    rep_limit = compiled.repetition_limit
    rep = rep_limit is not None and history_new.count(key) >= int(rep_limit)
    if rep:
        rule = term.get("repetition", "draw")
        if rule == "score":
            return _score_winner(compiled, p0, p1)
        if rule == "draw":
            return DRAW
    if full and term.get("full_board") == "score":
        return _score_winner(compiled, p0, p1)
    probe = State(p0, p1, next_turn, ply_new, history_new, ONGOING)
    if not _compute_actions(compiled, probe):
        rule = term.get("no_actions", "full_draw_else_mover_wins")
        if rule == "score":
            return _score_winner(compiled, p0, p1)
        if rule == "draw":
            return DRAW
        if rule == "mover_wins":
            return mover
        if rule == "full_draw_else_mover_wins":
            return DRAW if (full and not compiled.has_movement) else mover
        return mover
    return ONGOING


def step(compiled: CompiledRules, state: State, action: int) -> State:
    if state.result != ONGOING:
        raise ValueError("cannot step a finished game")
    if compiled.go_mode:
        next_turn = 1 - state.turn
        ply_new = state.ply + 1
        if action == compiled.pass_action:
            p0, p1 = state.p0, state.p1
            passes_new = state.passes + 1
            key = position_key(compiled, p0, p1, next_turn)
            history_new = state.history + (key,)
            if passes_new >= compiled.plan_passes_to_end or ply_new >= compiled.max_turns:
                term = compiled.termination
                rule = (
                    term.get("passes_end", "score")
                    if passes_new >= compiled.plan_passes_to_end
                    else term.get("ply_limit", "score")
                )
                result = _go_end_result(compiled, p0, p1) if rule == "score" else DRAW
            else:
                result = ONGOING
            return State(
                p0, p1, next_turn, ply_new, history_new, result, passes=passes_new
            )
        res = _go_place_result(compiled, state, action, False)
        if res is None:
            raise ValueError("illegal Go placement")
        p0, p1 = res
        key = position_key(compiled, p0, p1, next_turn)
        history_new = state.history + (key,)
        mover_spec = compiled.specs[state.turn]
        result: int | None = None
        if compiled.objective_plan.get(state.turn):
            mover_board = p0 if state.turn == 0 else p1
            if _has_win(compiled, mover_board, state.turn):
                result = (1 - state.turn) if mover_spec.misere else state.turn
        if result is None:
            if ply_new >= compiled.max_turns:
                term = compiled.termination
                result = (
                    _go_end_result(compiled, p0, p1)
                    if term.get("ply_limit", "score") == "score"
                    else DRAW
                )
            else:
                result = ONGOING
        return State(p0, p1, next_turn, ply_new, history_new, result, passes=0)
    if compiled.piece_mode:
        p0, p1, mover, _dest, captured_royal, pieces0, pieces1 = _apply_piece_move(
            compiled, state, action
        )
        next_turn = 1 - mover
        ply_new = state.ply + 1
        history_new = state.history
        mover_spec = compiled.specs[mover]
        result: int | None = None
        if captured_royal:
            result = mover
        elif compiled.objective_plan.get(mover):
            mover_board = p0 if mover == 0 else p1
            if _has_win(
                compiled, mover_board, mover, pieces0, pieces1, full_p0=p0, full_p1=p1
            ):
                result = (1 - mover) if mover_spec.misere else mover
        if result is None:
            term = compiled.termination
            full = (p0 | p1) & compiled.unblocked_mask == compiled.unblocked_mask
            if ply_new >= compiled.max_turns:
                result = (
                    _score_winner(compiled, p0, p1, pieces0, pieces1)
                    if term.get("ply_limit") == "score"
                    else DRAW
                )
            elif full and term.get("full_board") == "score":
                result = _score_winner(compiled, p0, p1, pieces0, pieces1)
            else:
                probe = State(
                    p0, p1, next_turn, ply_new, history_new, ONGOING, pieces0, pieces1
                )
                if _compute_actions(compiled, probe):
                    result = ONGOING
                elif compiled.royal_check:
                    result = (
                        mover
                        if piece_royal_attacked(compiled, next_turn, pieces0, pieces1)
                        else DRAW
                    )
                elif term.get("no_actions") == "score":
                    result = _score_winner(compiled, p0, p1, pieces0, pieces1)
                else:
                    result = mover
        return State(
            p0, p1, next_turn, ply_new, history_new, result, pieces0, pieces1
        )
    p0, p1, mover, _dest = apply_action(compiled, state, action)
    next_turn = 1 - state.turn
    ply_new = state.ply + 1
    key = position_key(compiled, p0, p1, next_turn)
    history_new = state.history + (key,)

    immediate: int | None = None
    mover_spec = compiled.specs[mover]
    if compiled.objective_plan.get(mover):
        mover_board = p0 if mover == 0 else p1
        if _has_win(compiled, mover_board, mover, full_p0=p0, full_p1=p1):
            immediate = (1 - mover) if mover_spec.misere else mover

    result = _make_result(
        compiled, p0, p1, next_turn, ply_new, history_new, mover, immediate
    )
    return State(p0, p1, next_turn, ply_new, history_new, result)


def _program_initial_bitboards(compiled: CompiledRules) -> tuple[int, int]:
    p0 = p1 = 0
    if compiled.initial == "corners":
        p0 |= 1 << 0
        p1 |= 1 << (compiled.n - 1)
    elif compiled.initial == "checker":
        blocked = compiled.blocked_mask
        for c in range(compiled.n):
            if blocked & (1 << c):
                continue
            x, y = c % compiled.w, c // compiled.w
            if (x + y) % 2 == 0:
                p0 |= 1 << c
            else:
                p1 |= 1 << c
    return p0, p1


def initial_state(compiled: CompiledRules) -> State:
    if compiled.go_mode:
        key0 = position_key(compiled, 0, 0, 0)
        return State(0, 0, 0, 0, (key0,), ONGOING, passes=0)
    if compiled.piece_mode:
        idx = {pid: i for i, pid in enumerate(compiled.piece_ids)}
        pieces0 = [0] * len(compiled.piece_ids)
        pieces1 = [0] * len(compiled.piece_ids)
        for player, cell, pid in compiled.initial_pieces:
            (pieces0 if player == 0 else pieces1)[idx[pid]] |= 1 << cell
        p0 = 0
        for bb in pieces0:
            p0 |= bb
        p1 = 0
        for bb in pieces1:
            p1 |= bb
        pieces0_t, pieces1_t = tuple(pieces0), tuple(pieces1)
        result = ONGOING
        for pl in (0, 1):
            spec = compiled.specs[pl]
            if compiled.objective_plan.get(pl):
                board = p0 if pl == 0 else p1
                if _has_win(
                    compiled, board, pl, pieces0_t, pieces1_t, full_p0=p0, full_p1=p1
                ):
                    result = (1 - pl) if spec.misere else pl
                    break
        st = State(p0, p1, 0, 0, (), result, pieces0_t, pieces1_t)
        if result == ONGOING and not _compute_actions(compiled, st):
            term = compiled.termination
            if compiled.royal_check:
                result = 1 if piece_royal_attacked(compiled, 0, pieces0_t, pieces1_t) else DRAW
            elif term.get("no_actions") == "score":
                result = _score_winner(compiled, p0, p1, pieces0_t, pieces1_t)
            elif term.get("no_actions") == "draw":
                result = DRAW
            else:
                result = 1
            st = State(p0, p1, 0, 0, (), result, pieces0_t, pieces1_t)
        return st
    p0, p1 = _program_initial_bitboards(compiled)
    key0 = position_key(compiled, p0, p1, 0)
    st = State(p0, p1, 0, 0, (key0,), ONGOING)
    result = ONGOING
    if compiled.objective_plan.get(0) or compiled.objective_plan.get(1):
        if compiled.objective_plan.get(0) and _has_win(compiled, p0, 0, full_p0=p0, full_p1=p1):
            result = 1 if compiled.specs[0].misere else 0
        elif compiled.objective_plan.get(1) and _has_win(compiled, p1, 1, full_p0=p0, full_p1=p1):
            result = 0 if compiled.specs[1].misere else 1
    if result == ONGOING:
        term = compiled.termination
        full = (p0 | p1) == compiled.unblocked_mask
        if full and term.get("full_board") == "score":
            result = _score_winner(compiled, p0, p1)
        elif not _compute_actions(compiled, st):
            rule = term.get("no_actions", "full_draw_else_mover_wins")
            if rule == "score":
                result = _score_winner(compiled, p0, p1)
            elif rule == "draw":
                result = DRAW
            elif rule == "full_draw_else_mover_wins" and full and not compiled.has_movement:
                result = DRAW
            else:
                result = 1  # player to move (P0) loses immediately
    if result != ONGOING:
        st = State(st.p0, st.p1, st.turn, st.ply, st.history, result)
    return st


__all__ = [
    "CompiledRules",
    "DRAW",
    "ONGOING",
    "State",
    "action_space_size",
    "apply_action",
    "compile_rules",
    "decode_action",
    "initial_state",
    "legal_actions",
    "position_key",
    "position_key_state",
    "step",
]
