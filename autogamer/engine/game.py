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
    BoardTopology,
    axial_to_hex,
    has_connection,
    has_connection_cells,
    has_group,
    has_group_adj,
    has_line,
    hex_to_axial,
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
    # remaining actions in the current turn for action-point programs
    actions_left: int = 0
    # sparse piece resources: sorted (cell, uses_left, cooldown_left); -1 uses = unlimited
    resources0: tuple[tuple[int, int, int], ...] = ()
    resources1: tuple[tuple[int, int, int], ...] = ()
    # phased objectives state
    phase: int = 0
    phase_plies: int = 0
    # per-turn tempo: 0 = placement step, 1 = movement step (mode="tempo")
    tempo_stage: int = 0
    # reserve/drop pools per player (0 unless setup.reserve is enabled)
    reserve0: int = 0
    reserve1: int = 0
    # forced multi-capture source cell (-1 unless setup.chain_capture is active)
    chain_cell: int = -1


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
        "topology",
        "topology_obj",
        "connect_custom",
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
        "piece_move_effects",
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
        "region_masks",
        "action_points",
        "piece_cooldowns",
        "piece_max_uses",
        "has_piece_resources",
        "phase_count",
        "phase_transitions",
        "reserve_enabled",
        "reserve_initial",
        "reserve_capture",
        "reserve_piece_type",
        "chain_capture",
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
        self.topology_obj = BoardTopology(
            w,
            h,
            self.blocked_cells,
            str(board.get("topology", "square") or "square"),
            board.get("edges") or (),
        )
        self.topology = self.topology_obj.topology
        raw_players = program.get("players") or []
        self.connect_custom = tuple(
            self.topology_obj.connection_sets(
                pl, raw_players[pl] if pl < len(raw_players) else None
            )
            for pl in (0, 1)
        )
        region_masks = []
        for region in setup.get("regions") or []:
            mask = 0
            for cell in region:
                ci = int(cell)
                if 0 <= ci < n:
                    mask |= 1 << ci
            if mask:
                region_masks.append(mask)
        self.region_masks = tuple(region_masks)
        spec0, spec1 = program_players(program)
        self.specs = (spec0, spec1)
        self.line_masks = (
            self.topology_obj.line_window_masks(spec0.k, spec0.directions)
            if spec0.win_type == "line"
            else (),
            self.topology_obj.line_window_masks(spec1.k, spec1.directions)
            if spec1.win_type == "line"
            else (),
        )
        self.win_type = spec0.win_type
        self.mode = str(setup.get("mode", "place"))
        self.initial = str(setup.get("initial", "none"))
        self.max_turns = int(setup.get("max_turns", 2 * n))
        self.action_points = int(setup.get("action_points", 1) or 1)
        self.repetition_limit = setup.get("repetition_limit")
        self.piece_mode = self.mode == "pieces"
        self.go_mode = self.mode == "go"
        self.pieces = tuple(setup.get("pieces") or ())
        self.piece_ids = tuple(str(p.get("id", "")) for p in self.pieces)
        self.piece_royal = tuple(bool(p.get("royal")) for p in self.pieces)
        self.piece_cooldowns = tuple(
            int(p.get("cooldown", 0) or 0) for p in self.pieces
        )
        self.piece_max_uses = tuple(
            int(p.get("max_uses", 0) or 0) for p in self.pieces
        )
        self.has_piece_resources = bool(
            self.piece_mode
            and any(c > 0 for c in self.piece_cooldowns)
            or (self.piece_mode and any(u > 0 for u in self.piece_max_uses))
        )
        res_cfg = setup.get("reserve")
        res_cfg = res_cfg if isinstance(res_cfg, dict) else None
        self.reserve_enabled = bool(res_cfg is not None)
        if res_cfg is not None:
            init_r = list(res_cfg.get("initial") or [0, 0])
            self.reserve_initial = (int(init_r[0]), int(init_r[1]))
            self.reserve_capture = bool(res_cfg.get("capture_to_reserve", False))
            rid = res_cfg.get("piece")
            self.reserve_piece_type = (
                self.piece_ids.index(str(rid))
                if self.piece_mode and rid is not None and str(rid) in self.piece_ids
                else -1
            )
        else:
            self.reserve_initial = (0, 0)
            self.reserve_capture = False
            self.reserve_piece_type = -1
        self.chain_capture = bool(setup.get("chain_capture", False))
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
        self.feature_channels = (
            ((2 * len(self.pieces) + 3) + (4 if self.has_piece_resources else 0))
            if self.piece_mode
            else 5
        )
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
        setup_phases = setup.get("phases") or []
        obj_phases = [
            int(o.get("phase", 0) or 0)
            for o in (program.get("objectives") or [])
            if isinstance(o, dict) and o.get("phase") is not None
        ]
        self.phase_count = max(
            [1, len(setup_phases)] + [p + 1 for p in obj_phases]
        )
        self.phase_transitions: list[dict[str, Any]] = []
        for t in program.get("triggers") or []:
            if not isinstance(t, dict):
                continue
            for eff in t.get("effects") or []:
                if not isinstance(eff, dict) or eff.get("effect") != "advance_phase":
                    continue
                when = t.get("when")
                code = None
                if when is not None and not (
                    when.get("op") == "const" and when.get("value") is True
                ):
                    try:
                        code = compile_expr_cached(when)
                    except Exception:
                        code = None
                self.phase_transitions.append(
                    {
                        "id": t.get("id"),
                        "from": int(eff.get("from", 0)),
                        "to": int(eff.get("to", int(eff.get("from", 0)) + 1)),
                        "after_plies": (
                            int(eff["after_plies"])
                            if eff.get("after_plies") is not None
                            else None
                        ),
                        "on_capture": bool(eff.get("on_capture", False)),
                        "when_code": code,
                    }
                )
        self.action_kinds = {
            str(a.get("kind"))
            for a in (program.get("actions") or [])
            if isinstance(a, dict) and a.get("kind")
        }
        self.has_movement = self.piece_mode or any(
            spec.movement is not None for spec in self.specs
        )

        self.ortho_nbrs = self.topology_obj.neighbors
        self.king_nbrs = self.topology_obj.king_neighbors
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
                rays = (
                    self.topology_obj.axis_rays
                    if mv == "slide"
                    else self.topology_obj.king_rays
                )
                self.move_tables[mv] = ("rays", rays)
            elif mv == "any":
                self.move_tables[mv] = ("any", None)
        self.capture_rays = self.topology_obj.axis_rays
        self.swap_action = n + n * n
        # Go reuses the spare swap slot as its pass action.
        self.pass_action = self.swap_action if self.go_mode else -1
        self.action_space = action_space_size(n)

        self.piece_leapers: tuple[Any, ...] = ()
        self.piece_rays: tuple[Any, ...] = ()
        self.piece_move_effects: tuple[dict[int, tuple[str, int | None]], ...] = ()
        if self.piece_mode:
            leapers_players = []
            rays_players = []
            effects_players = []
            for player in (0, 1):
                leapers_types = []
                rays_types = []
                effects: dict[int, tuple[str, int | None]] = {}
                for ti_piece, piece in enumerate(self.pieces):
                    leaper_cells = []
                    ray_cells_list = []
                    for src in range(n):
                        x0, y0 = src % w, src // w
                        leaper_map: dict[tuple[int, str, int | None], list[bool]] = {}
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
                            disp = str(pat.get("displacement", "none") or "none")
                            if disp not in ("none", "push", "swap"):
                                disp = "none"
                            max_range = pat.get("max_range")
                            is_hex = self.topology == "hex"
                            q0, r0 = hex_to_axial(src, w, h) if is_hex else (0, 0)
                            for dx, dy in steps:
                                if is_hex:
                                    dst = axial_to_hex(q0 + dx, r0 + dy, w, h)
                                    if dst is None or (self.blocked_mask & (1 << dst)):
                                        continue
                                    push_cell = None
                                    if disp == "push":
                                        pc_hex = axial_to_hex(q0 + 2 * dx, r0 + 2 * dy, w, h)
                                        if pc_hex is not None and not (self.blocked_mask & (1 << pc_hex)):
                                            push_cell = pc_hex
                                else:
                                    nx, ny = x0 + dx, y0 + dy
                                    if not (0 <= nx < w and 0 <= ny < h):
                                        continue
                                    dst = ny * w + nx
                                    if self.blocked_mask & (1 << dst):
                                        continue
                                    push_cell = None
                                    if disp == "push":
                                        sdx = 0 if dx == 0 else (1 if dx > 0 else -1)
                                        sdy = 0 if dy == 0 else (1 if dy > 0 else -1)
                                        px, py = nx + sdx, ny + sdy
                                        if 0 <= px < w and 0 <= py < h:
                                            pc = py * w + px
                                            if not (self.blocked_mask & (1 << pc)):
                                                push_cell = pc
                                key = (dst, disp, push_cell)
                                entry = leaper_map.setdefault(key, [False, False])
                                entry[0] = entry[0] or allow_empty
                                entry[1] = entry[1] or allow_capture
                                aid = n + src * n + dst
                                ekey = ti_piece * self.action_space + aid
                                if disp != "none" and ekey not in effects:
                                    effects[ekey] = (disp, push_cell)
                            for dx, dy in rays:
                                cells = []
                                push_cells: list[int | None] = []
                                steps_taken = 0
                                if is_hex:
                                    while True:
                                        if max_range is not None and steps_taken >= int(max_range):
                                            break
                                        dst = axial_to_hex(q0 + dx * (steps_taken + 1), r0 + dy * (steps_taken + 1), w, h)
                                        if dst is None or (self.blocked_mask & (1 << dst)):
                                            break
                                        cells.append(dst)
                                        pc = None
                                        if disp == "push":
                                            cand_pc = axial_to_hex(q0 + dx * (steps_taken + 2), r0 + dy * (steps_taken + 2), w, h)
                                            if cand_pc is not None and not (self.blocked_mask & (1 << cand_pc)):
                                                pc = cand_pc
                                        push_cells.append(pc)
                                        steps_taken += 1
                                else:
                                    nx, ny = x0 + dx, y0 + dy
                                    while 0 <= nx < w and 0 <= ny < h:
                                        if max_range is not None and steps_taken >= int(max_range):
                                            break
                                        dst = ny * w + nx
                                        if self.blocked_mask & (1 << dst):
                                            break
                                        cells.append(dst)
                                        pc = None
                                        if disp == "push":
                                            px, py = nx + dx, ny + dy
                                            if 0 <= px < w and 0 <= py < h:
                                                cand_pc = py * w + px
                                                if not (self.blocked_mask & (1 << cand_pc)):
                                                    pc = cand_pc
                                        push_cells.append(pc)
                                        steps_taken += 1
                                        nx += dx
                                        ny += dy
                                if cells:
                                    aid_dummy = None
                                    for idx_c, dst_c in enumerate(cells):
                                        aid = n + src * n + dst_c
                                        ekey = ti_piece * self.action_space + aid
                                        if disp != "none" and ekey not in effects:
                                            effects[ekey] = (disp, push_cells[idx_c])
                                    ray_entries.append(
                                        (
                                            tuple(cells),
                                            allow_empty,
                                            allow_capture,
                                            disp,
                                            tuple(push_cells),
                                        )
                                    )
                        leaper_cells.append(
                            tuple(
                                (dst, flags[0], flags[1], disp, push_cell)
                                for (dst, disp, push_cell), flags in sorted(
                                    leaper_map.items(),
                                    key=lambda kv: (kv[0][0], kv[0][2] is None, kv[0][1], kv[0][2] or -1),
                                )
                            )
                        )
                        ray_cells_list.append(tuple(ray_entries))
                    leapers_types.append(tuple(leaper_cells))
                    rays_types.append(tuple(ray_cells_list))
                leapers_players.append(tuple(leapers_types))
                rays_players.append(tuple(rays_types))
                effects_players.append(effects)
            self.piece_leapers = tuple(leapers_players)
            self.piece_rays = tuple(rays_players)
            self.piece_move_effects = tuple(effects_players)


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


def position_key(
    compiled: CompiledRules,
    p0: int,
    p1: int,
    turn: int,
    actions_left: int = 0,
    phase: int = 0,
    phase_plies: int = 0,
    tempo_stage: int = 0,
    reserve0: int = 0,
    reserve1: int = 0,
    chain_cell: int = -1,
) -> int:
    n = compiled.n
    key = p0 | (p1 << n) | (turn << (2 * n))
    shift = 2 * n + 1
    if int(getattr(compiled, "action_points", 1) or 1) > 1:
        key |= (int(actions_left) & 0x7) << shift
        shift += 3
    if int(getattr(compiled, "phase_count", 1) or 1) > 1:
        key |= (int(phase) & 0x3) << shift
        shift += 2
        key |= (int(phase_plies) & 0x7F) << shift
        shift += 7
    if str(getattr(compiled, "mode", "")) == "tempo":
        key |= (int(tempo_stage) & 0x1) << shift
        shift += 1
    if bool(getattr(compiled, "reserve_enabled", False)):
        key |= (int(reserve0) & 0x3F) << shift
        shift += 6
        key |= (int(reserve1) & 0x3F) << shift
        shift += 6
    if bool(getattr(compiled, "chain_capture", False)):
        key |= (int(chain_cell) + 1 & 0x7F) << shift
    return key


def position_key_state(compiled: CompiledRules, state: State) -> int:
    return position_key(
        compiled,
        state.p0,
        state.p1,
        state.turn,
        int(getattr(state, "actions_left", 0) or 0),
        int(getattr(state, "phase", 0) or 0),
        int(getattr(state, "phase_plies", 0) or 0),
        int(getattr(state, "tempo_stage", 0) or 0),
        int(getattr(state, "reserve0", 0) or 0),
        int(getattr(state, "reserve1", 0) or 0),
        int(getattr(state, "chain_cell", -1)),
    )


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


def _resources_dict(entries: tuple[tuple[int, int, int], ...]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for item in entries or ():
        out[int(item[0])] = [int(item[1]), int(item[2])]
    return out


def _resources_tuple(res: dict[int, list[int]]) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        sorted((int(cell), int(vals[0]), int(vals[1])) for cell, vals in res.items())
    )


def _initial_piece_resources(
    compiled: CompiledRules, player: int
) -> tuple[tuple[int, int, int], ...]:
    if not compiled.piece_mode or not compiled.has_piece_resources:
        return ()
    idx = {pid: i for i, pid in enumerate(compiled.piece_ids)}
    out: list[tuple[int, int, int]] = []
    for pl, cell, pid in compiled.initial_pieces:
        if int(pl) != int(player):
            continue
        ti = idx.get(str(pid))
        if ti is None:
            continue
        cd = compiled.piece_cooldowns[ti]
        mu = compiled.piece_max_uses[ti]
        if cd > 0 or mu > 0:
            out.append((int(cell), int(mu) if mu > 0 else -1, 0))
    return tuple(sorted(out))


def _decay_resources(
    entries: tuple[tuple[int, int, int], ...]
) -> tuple[tuple[int, int, int], ...]:
    if not entries:
        return entries
    return tuple(
        (int(cell), int(uses), max(0, int(cd) - 1))
        for cell, uses, cd in entries
    )


def _piece_resource_blocked(compiled: CompiledRules, res: dict[int, list[int]], cell: int) -> bool:
    vals = res.get(int(cell))
    if vals is None:
        return False
    uses, cd = int(vals[0]), int(vals[1])
    return cd > 0 or (uses >= 0 and uses <= 0)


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
    own_res = _resources_dict(state.resources0 if player == 0 else state.resources1)
    for t, own in enumerate(own_pieces):
        bits = own
        while bits:
            lsb = bits & -bits
            src = lsb.bit_length() - 1
            bits ^= lsb
            if _piece_resource_blocked(compiled, own_res, src):
                continue
            base = n + src * n
            for dst, allow_empty, allow_capture, disp, push_cell in leapers_p[t][src]:
                bit = 1 << dst
                if occupied & bit:
                    if not (opp_board & bit and allow_capture):
                        continue
                    if disp == "push":
                        if (
                            push_cell is None
                            or push_cell == src
                            or (occupied & (1 << push_cell))
                        ):
                            continue
                elif not allow_empty:
                    continue
                a = base + dst
                if a not in seen:
                    seen.add(a)
                    acts.append(a)
            for cells, allow_empty, allow_capture, disp, push_cells in rays_p[t][src]:
                for idx_c, dst in enumerate(cells):
                    bit = 1 << dst
                    if occupied & bit:
                        if opp_board & bit and allow_capture:
                            if disp == "push":
                                push_cell = push_cells[idx_c]
                                if (
                                    push_cell is None
                                    or push_cell == src
                                    or (occupied & (1 << push_cell))
                                ):
                                    break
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
    effects_p = compiled.piece_move_effects[player] if compiled.piece_move_effects else {}
    if effects_p:
        filtered_acts: list[int] = []
        for a in acts:
            src = (a - n) // n
            t_here = -1
            for ti, bb in enumerate(own_pieces):
                if bb & (1 << src):
                    t_here = ti
                    break
            eff = effects_p.get(t_here * compiled.action_space + a)
            if eff is not None and eff[0] == "push":
                pc = eff[1]
                if pc is None or pc == src or (occupied & (1 << pc)):
                    continue
            filtered_acts.append(a)
        acts = filtered_acts
    legality_other = [
        l
        for l in getattr(compiled, "legality_plan", [])
        if l.get("applies_to", "mover") == "mover" and l.get("id") != "royal_safety"
    ]
    if getattr(compiled, "royal_check", False) or legality_other:
        safe: list[int] = []
        for a in acts:
            try:
                (
                    np0,
                    np1,
                    _mover,
                    _dst,
                    _royal,
                    npieces0,
                    npieces1,
                    nres0,
                    nres1,
                ) = _apply_piece_move(compiled, state, a)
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
        piece_acts = _piece_legal_actions(compiled, state)
        if bool(getattr(compiled, "reserve_enabled", False)):
            res_now = state.reserve0 if state.turn == 0 else state.reserve1
            if res_now > 0:
                occupied_r = state.p0 | state.p1 | compiled.blocked_mask
                drops = [
                    c
                    for c in range(compiled.n)
                    if not (occupied_r & (1 << c))
                ]
                piece_acts = drops + piece_acts
        if (
            compiled.action_points > 1
            and state.actions_left < compiled.action_points
        ):
            piece_acts = piece_acts + [compiled.swap_action]
        return piece_acts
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
    elif mode == "tempo":
        stage = int(getattr(state, "tempo_stage", 0) or 0)
        if stage == 0 and "place" in kinds and spec.placement is not None:
            actions = _placement_actions(compiled, spec, own, opp, empty, state.turn)
        if not actions and "move" in kinds and spec.movement is not None:
            actions = _move_actions(compiled, spec, own, opp, empty, state.turn)
    if bool(getattr(compiled, "reserve_enabled", False)):
        res_now = state.reserve0 if state.turn == 0 else state.reserve1
        if res_now > 0:
            drops = [
                c
                for c in range(compiled.n)
                if not ((occupied | compiled.blocked_mask) & (1 << c))
            ]
            actions = drops + actions
    if bool(getattr(compiled, "chain_capture", False)):
        chain_src = int(getattr(state, "chain_cell", -1))
        if chain_src >= 0:
            filtered_chain: list[int] = []
            for a in actions:
                if compiled.n <= a < compiled.swap_action:
                    q_c = a - compiled.n
                    if q_c // compiled.n == chain_src and _classic_move_is_capture(
                        compiled, state, a
                    ):
                        filtered_chain.append(a)
            actions = filtered_chain
    if (
        "swap" in kinds
        and compiled.plan_pie_swap
        and state.ply == 1
        and state.turn == 1
        and occupied.bit_count() == 1
    ):
        actions = actions + [compiled.swap_action]
    if compiled.action_points > 1 and state.actions_left < compiled.action_points:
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


def apply_action(compiled: CompiledRules, state: State, action: int) -> tuple[int, int, int, int, int]:
    """Apply a legal action; return (p0, p1, mover, dest_cell, captured) without resolving."""
    n = compiled.n
    mover = state.turn
    p0, p1 = state.p0, state.p1
    if action == compiled.swap_action:
        p0, p1 = p1, p0
        return p0, p1, mover, -1, 0
    if state.turn == 0:
        own, opp = p0, p1
    else:
        own, opp = p1, p0
    opp_before = opp.bit_count()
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
    captured = max(0, opp_before - opp.bit_count())
    if state.turn == 0:
        p0, p1 = own, opp
    else:
        p1, p0 = own, opp
    return p0, p1, mover, dest, captured


def _classic_move_is_capture(
    compiled: CompiledRules, state: State, action: int
) -> bool:
    if action < compiled.n or action >= compiled.swap_action:
        return False
    try:
        _p0, _p1, _mover, _dest, captured = apply_action(compiled, state, action)
    except Exception:
        return False
    return captured > 0


def _apply_piece_move(
    compiled: CompiledRules, state: State, action: int
) -> tuple[
    int,
    int,
    int,
    int,
    bool,
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[int, int, int], ...],
    tuple[tuple[int, int, int], ...],
]:
    n = compiled.n
    if bool(getattr(compiled, "reserve_enabled", False)) and action < n:
        dst = action
        mover = state.turn
        if compiled.blocked_mask & (1 << dst):
            raise ValueError("reserve drop on blocked cell")
        if (state.p0 | state.p1) & (1 << dst):
            raise ValueError("reserve drop on occupied cell")
        t_drop = int(getattr(compiled, "reserve_piece_type", -1))
        if t_drop < 0 or t_drop >= len(compiled.piece_ids):
            raise ValueError("no reserve drop piece type")
        pieces0 = list(state.pieces0)
        pieces1 = list(state.pieces1)
        mover_pieces = pieces0 if mover == 0 else pieces1
        mover_pieces[t_drop] |= 1 << dst
        res0 = _resources_dict(state.resources0)
        res1 = _resources_dict(state.resources1)
        if compiled.has_piece_resources:
            mover_res = res0 if mover == 0 else res1
            mu = int(compiled.piece_max_uses[t_drop])
            cd_cfg = int(compiled.piece_cooldowns[t_drop])
            if mu > 0 or cd_cfg > 0:
                mover_res[int(dst)] = [mu if mu > 0 else -1, 0]
        p0 = 0
        for bb in pieces0:
            p0 |= bb
        p1 = 0
        for bb in pieces1:
            p1 |= bb
        return (
            p0,
            p1,
            mover,
            dst,
            False,
            tuple(pieces0),
            tuple(pieces1),
            _resources_tuple(res0),
            _resources_tuple(res1),
        )
    if action < n or action >= compiled.swap_action:
        raise ValueError("piece rulesets only support move or drop actions")
    q = action - n
    src, dst = q // n, q % n
    mover = state.turn
    pieces0 = list(state.pieces0)
    pieces1 = list(state.pieces1)
    mover_pieces = pieces0 if mover == 0 else pieces1
    opp_pieces = pieces1 if mover == 0 else pieces0
    res0 = _resources_dict(state.resources0)
    res1 = _resources_dict(state.resources1)
    mover_res = res0 if mover == 0 else res1
    opp_res = res1 if mover == 0 else res0
    sbit, dbit = 1 << src, 1 << dst
    piece_type = -1
    for t, bb in enumerate(mover_pieces):
        if bb & sbit:
            piece_type = t
            break
    if piece_type < 0:
        raise ValueError("illegal move source")
    if _piece_resource_blocked(compiled, mover_res, src):
        raise ValueError("piece is resting or out of uses")
    mover_pieces[piece_type] &= ~sbit
    captured_royal = False
    effect = getattr(compiled, "piece_move_effects", ((), ()))[mover].get(
        piece_type * compiled.action_space + action, ("none", None)
    )
    disp, push_cell = effect
    occupied = 0
    for bb in pieces0:
        occupied |= bb
    for bb in pieces1:
        occupied |= bb
    opp_type = -1
    for t, bb in enumerate(opp_pieces):
        if bb & dbit:
            opp_type = t
            break
    if opp_type >= 0:
        if disp == "swap":
            opp_pieces[opp_type] = (opp_pieces[opp_type] & ~dbit) | sbit
        elif disp == "push":
            if push_cell is None or push_cell == src or (occupied & (1 << push_cell)):
                raise ValueError("illegal push destination")
            opp_pieces[opp_type] = (opp_pieces[opp_type] & ~dbit) | (1 << push_cell)
        else:
            opp_pieces[opp_type] = opp_pieces[opp_type] & ~dbit
            captured_royal = bool(compiled.piece_royal[opp_type])
    mover_pieces[piece_type] |= dbit
    # Move piece resources with the piece (including swap/push effects).
    if compiled.has_piece_resources:
        mv = mover_res.pop(int(src), None)
        if mv is None and (
            compiled.piece_cooldowns[piece_type] > 0
            or compiled.piece_max_uses[piece_type] > 0
        ):
            mu = compiled.piece_max_uses[piece_type]
            mv = [int(mu) if mu > 0 else -1, 0]
        if mv is not None:
            if mv[0] >= 0:
                mv[0] = max(0, int(mv[0]) - 1)
            cd_cfg = int(compiled.piece_cooldowns[piece_type])
            mv[1] = cd_cfg + 1 if cd_cfg > 0 else 0
            mover_res[int(dst)] = [int(mv[0]), int(mv[1])]
        if opp_type >= 0:
            if disp == "swap":
                ov = opp_res.pop(int(dst), None)
                if ov is None and (
                    compiled.piece_cooldowns[opp_type] > 0
                    or compiled.piece_max_uses[opp_type] > 0
                ):
                    mu = compiled.piece_max_uses[opp_type]
                    ov = [int(mu) if mu > 0 else -1, 0]
                if ov is not None:
                    opp_res[int(src)] = [int(ov[0]), int(ov[1])]
            elif disp == "push":
                ov = opp_res.pop(int(dst), None)
                if ov is None and (
                    compiled.piece_cooldowns[opp_type] > 0
                    or compiled.piece_max_uses[opp_type] > 0
                ):
                    mu = compiled.piece_max_uses[opp_type]
                    ov = [int(mu) if mu > 0 else -1, 0]
                if ov is not None:
                    opp_res[int(push_cell)] = [int(ov[0]), int(ov[1])]
            else:
                opp_res.pop(int(dst), None)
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
    return (
        p0,
        p1,
        mover,
        dst,
        captured_royal,
        tuple(pieces0),
        tuple(pieces1),
        _resources_tuple(res0),
        _resources_tuple(res1),
    )


def _has_win(
    compiled: CompiledRules,
    board: int,
    player: int,
    pieces0: tuple[int, ...] = (),
    pieces1: tuple[int, ...] = (),
    full_p0: int | None = None,
    full_p1: int | None = None,
    phase: int = 0,
) -> bool:
    entries = [
        e
        for e in compiled.objective_plan.get(player, [])
        if int(e.get("phase", 0) or 0) == int(phase)
    ]
    if not entries:
        return False
    fast = compiled.objective_fast.get(player)
    if len(entries) == 1 and fast is not None and int(fast.get("player", player)) == player:
        kind = fast.get("kind")
        if kind == "line":
            masks = compiled.topology_obj.line_window_masks(
                int(fast.get("k", 3)),
                tuple(fast.get("directions") or ()),
            )
            return has_line(board, masks)
        if kind == "group":
            diag = bool(fast.get("diagonal")) and compiled.topology == "square"
            nbrs = compiled.king_nbrs if diag else compiled.ortho_nbrs
            return has_group_adj(board, int(fast.get("k", 3)), nbrs)
        if kind == "connect":
            src = str(fast.get("source") or "")
            tgt = str(fast.get("target") or "")
            default_pair = ("top", "bottom") if player == 0 else ("left", "right")
            raw_spec = None
            if player < len(compiled.program.get("players") or []):
                raw_spec = compiled.program["players"][player]
            has_custom = bool(
                raw_spec
                and (raw_spec.get("connect_from") is not None or raw_spec.get("connect_to") is not None)
            )
            if has_custom and (src, tgt) == default_pair:
                starts, targets = compiled.connect_custom[player]
            else:
                starts = compiled.topology_obj.edge_cells(src)
                targets = compiled.topology_obj.edge_cells(tgt)
            return has_connection_cells(board, starts, targets, compiled.ortho_nbrs)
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
    actions_left: int = 0,
    phase: int = 0,
    phase_plies: int = 0,
    tempo_stage: int = 0,
    reserve0: int = 0,
    reserve1: int = 0,
    chain_cell: int = -1,
) -> int:
    if immediate_winner is not None:
        return immediate_winner
    term = compiled.termination
    full = (p0 | p1) & compiled.unblocked_mask == compiled.unblocked_mask
    if ply_new >= compiled.max_turns:
        return _score_winner(compiled, p0, p1) if term.get("ply_limit") == "score" else DRAW
    key = position_key(
        compiled,
        p0,
        p1,
        next_turn,
        actions_left,
        phase,
        phase_plies,
        tempo_stage,
        reserve0,
        reserve1,
        chain_cell,
    )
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
    probe = State(
        p0,
        p1,
        next_turn,
        ply_new,
        history_new,
        ONGOING,
        actions_left=actions_left,
        phase=phase,
        phase_plies=phase_plies,
        tempo_stage=tempo_stage,
        reserve0=reserve0,
        reserve1=reserve1,
        chain_cell=chain_cell,
    )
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


def _phase_after_action(
    compiled: CompiledRules,
    p0: int,
    p1: int,
    pieces0: tuple[int, ...],
    pieces1: tuple[int, ...],
    mover: int,
    next_turn: int,
    ply_new: int,
    phase: int,
    phase_plies: int,
    result: int,
    captured: bool,
) -> tuple[int, int, int]:
    if int(getattr(compiled, "phase_count", 1) or 1) <= 1:
        return phase, phase_plies, result
    new_plies = int(phase_plies) + 1
    if result != ONGOING:
        return phase, new_plies, result
    old_phase = phase
    if phase < compiled.phase_count - 1:
        for tr in getattr(compiled, "phase_transitions", ()):
            if int(tr.get("from", 0)) != phase:
                continue
            met = True
            has_cond = False
            if tr.get("after_plies") is not None:
                has_cond = True
                if new_plies < int(tr["after_plies"]):
                    met = False
            if tr.get("on_capture"):
                has_cond = True
                if not captured:
                    met = False
            if tr.get("when_code") is not None:
                has_cond = True
                try:
                    runtime = ProgramRuntime(
                        compiled,
                        p0=p0,
                        p1=p1,
                        pieces0=pieces0,
                        pieces1=pieces1,
                        player=mover,
                        turn=next_turn,
                        ply=ply_new,
                    )
                    if not bool(
                        runtime.eval_code(
                            tr["when_code"],
                            {
                                "player": mover,
                                "mover": mover,
                                "opponent": 1 - mover,
                                "turn": next_turn,
                                "ply": ply_new,
                                "phase": phase,
                                "phase_plies": new_plies,
                                "captured": 1 if captured else 0,
                            },
                        )
                    ):
                        met = False
                except Exception:
                    met = False
            if has_cond and met:
                phase += 1
                new_plies = 0
                break
    if phase != old_phase:
        for pl in (mover, 1 - mover):
            if compiled.objective_plan.get(pl):
                board = p0 if pl == 0 else p1
                if _has_win(
                    compiled,
                    board,
                    pl,
                    pieces0,
                    pieces1,
                    full_p0=p0,
                    full_p1=p1,
                    phase=phase,
                ):
                    result = (1 - pl) if compiled.specs[pl].misere else pl
                    break
    return phase, new_plies, result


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
            if _has_win(compiled, mover_board, state.turn, phase=getattr(state, "phase", 0)):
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
        captured_go = (
            (state.p1 if state.turn == 0 else state.p0).bit_count()
            > (p1 if state.turn == 0 else p0).bit_count()
        )
        phase_new, phase_plies_new, result = _phase_after_action(
            compiled,
            p0,
            p1,
            (),
            (),
            state.turn,
            next_turn,
            ply_new,
            int(getattr(state, "phase", 0) or 0),
            int(getattr(state, "phase_plies", 0) or 0),
            result,
            captured_go,
        )
        if phase_count_gt1 := (int(getattr(compiled, "phase_count", 1) or 1) > 1):
            if history_new:
                history_new = history_new[:-1] + (
                    position_key(
                        compiled,
                        p0,
                        p1,
                        next_turn,
                        0,
                        phase_new,
                        phase_plies_new,
                    ),
                )
        return State(
            p0,
            p1,
            next_turn,
            ply_new,
            history_new,
            result,
            passes=0,
            phase=phase_new,
            phase_plies=phase_plies_new,
        )
    if compiled.action_points > 1 and action == compiled.swap_action:
        if state.actions_left >= compiled.action_points:
            raise ValueError("illegal end-turn before acting")
        mover = state.turn
        next_turn = 1 - mover
        ply_new = state.ply + 1
        actions_new = compiled.action_points
        key = position_key(
            compiled,
            state.p0,
            state.p1,
            next_turn,
            actions_new,
            int(getattr(state, "phase", 0) or 0),
            int(getattr(state, "phase_plies", 0) or 0),
        )
        history_new = state.history + (key,)
        next_res0 = state.resources0
        next_res1 = state.resources1
        if compiled.has_piece_resources:
            if next_turn == 0:
                next_res0 = _decay_resources(next_res0)
            else:
                next_res1 = _decay_resources(next_res1)
        result = _make_result(
            compiled,
            state.p0,
            state.p1,
            next_turn,
            ply_new,
            history_new,
            mover,
            None,
            actions_left=actions_new,
            phase=int(getattr(state, "phase", 0) or 0),
            phase_plies=int(getattr(state, "phase_plies", 0) or 0),
        )
        phase_new, phase_plies_new, result = _phase_after_action(
            compiled,
            state.p0,
            state.p1,
            state.pieces0,
            state.pieces1,
            mover,
            next_turn,
            ply_new,
            int(getattr(state, "phase", 0) or 0),
            int(getattr(state, "phase_plies", 0) or 0),
            result,
            False,
        )
        if int(getattr(compiled, "phase_count", 1) or 1) > 1 and history_new:
            history_new = history_new[:-1] + (
                position_key(
                    compiled,
                    state.p0,
                    state.p1,
                    next_turn,
                    actions_new,
                    phase_new,
                    phase_plies_new,
                ),
            )
        return State(
            state.p0,
            state.p1,
            next_turn,
            ply_new,
            history_new,
            result,
            state.pieces0,
            state.pieces1,
            state.passes,
            actions_new if result == ONGOING else 0,
            next_res0,
            next_res1,
            phase_new,
            phase_plies_new,
        )
    if compiled.piece_mode:
        (
            p0,
            p1,
            mover,
            _dest,
            captured_royal,
            pieces0,
            pieces1,
            res0,
            res1,
        ) = _apply_piece_move(compiled, state, action)
        reserve0 = state.reserve0
        reserve1 = state.reserve1
        before_opp_piece_count = sum(
            int(bb).bit_count()
            for bb in (state.pieces1 if state.turn == 0 else state.pieces0)
        )
        after_opp_piece_count = sum(
            int(bb).bit_count() for bb in (pieces1 if state.turn == 0 else pieces0)
        )
        if bool(getattr(compiled, "reserve_enabled", False)):
            if action < compiled.n:
                if mover == 0:
                    reserve0 = max(0, int(reserve0) - 1)
                else:
                    reserve1 = max(0, int(reserve1) - 1)
            elif bool(getattr(compiled, "reserve_capture", False)) and after_opp_piece_count < before_opp_piece_count:
                gained = before_opp_piece_count - after_opp_piece_count
                if mover == 0:
                    reserve0 = int(reserve0) + gained
                else:
                    reserve1 = int(reserve1) + gained
        ply_new = state.ply + 1
        if compiled.action_points > 1:
            current_left = state.actions_left if state.actions_left > 0 else compiled.action_points
            left_after = current_left - 1
            if left_after > 0:
                next_turn = mover
                actions_new = left_after
            else:
                next_turn = 1 - mover
                actions_new = compiled.action_points
        else:
            next_turn = 1 - mover
            actions_new = 0
        if compiled.has_piece_resources and next_turn != mover:
            if next_turn == 0:
                res0 = _decay_resources(res0)
            else:
                res1 = _decay_resources(res1)
        key = position_key(
            compiled, p0, p1, next_turn, actions_new,
            reserve0=reserve0, reserve1=reserve1,
        )
        history_new = state.history + (key,) if compiled.action_points > 1 else state.history
        mover_spec = compiled.specs[mover]
        result: int | None = None
        if captured_royal:
            result = mover
        elif compiled.objective_plan.get(mover):
            mover_board = p0 if mover == 0 else p1
            if _has_win(
                compiled,
                mover_board,
                mover,
                pieces0,
                pieces1,
                full_p0=p0,
                full_p1=p1,
                phase=int(getattr(state, "phase", 0) or 0),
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
                    p0,
                    p1,
                    next_turn,
                    ply_new,
                    history_new,
                    ONGOING,
                    pieces0,
                    pieces1,
                    actions_left=actions_new,
                    resources0=res0,
                    resources1=res1,
                    phase=int(getattr(state, "phase", 0) or 0),
                    phase_plies=int(getattr(state, "phase_plies", 0) or 0),
                    reserve0=reserve0,
                    reserve1=reserve1,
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
        phase_new, phase_plies_new, result = _phase_after_action(
            compiled,
            p0,
            p1,
            pieces0,
            pieces1,
            mover,
            next_turn,
            ply_new,
            int(getattr(state, "phase", 0) or 0),
            int(getattr(state, "phase_plies", 0) or 0),
            result,
            after_opp_piece_count < before_opp_piece_count,
        )
        if int(getattr(compiled, "phase_count", 1) or 1) > 1 and history_new:
            history_new = history_new[:-1] + (
                position_key(
                    compiled,
                    p0,
                    p1,
                    next_turn,
                    actions_new,
                    phase_new,
                    phase_plies_new,
                    reserve0=reserve0,
                    reserve1=reserve1,
                ),
            )
        return State(
            p0,
            p1,
            next_turn,
            ply_new,
            history_new,
            result,
            pieces0,
            pieces1,
            actions_left=actions_new if result == ONGOING else 0,
            resources0=res0,
            resources1=res1,
            phase=phase_new,
            phase_plies=phase_plies_new,
            reserve0=reserve0,
            reserve1=reserve1,
        )
    reserve0 = state.reserve0
    reserve1 = state.reserve1
    is_reserve_drop = bool(getattr(compiled, "reserve_enabled", False)) and action < compiled.n
    if is_reserve_drop:
        mover = state.turn
        dest = action
        bit = 1 << dest
        if (compiled.blocked_mask | state.p0 | state.p1) & bit:
            raise ValueError("illegal reserve drop destination")
        if mover == 0:
            if reserve0 <= 0:
                raise ValueError("no reserve stones left")
            reserve0 -= 1
            p0, p1 = state.p0 | bit, state.p1
        else:
            if reserve1 <= 0:
                raise ValueError("no reserve stones left")
            reserve1 -= 1
            p0, p1 = state.p0, state.p1 | bit
        captured_action = 0
    else:
        p0, p1, mover, dest, captured_action = apply_action(compiled, state, action)
        if (
            bool(getattr(compiled, "reserve_enabled", False))
            and bool(getattr(compiled, "reserve_capture", False))
            and captured_action > 0
            and compiled.capture_effect[mover] != "flip"
        ):
            if mover == 0:
                reserve0 += captured_action
            else:
                reserve1 += captured_action
    ply_new = state.ply + 1
    chain_new = -1
    if (
        bool(getattr(compiled, "chain_capture", False))
        and not is_reserve_drop
        and compiled.n <= action < compiled.swap_action
        and captured_action > 0
    ):
        probe_chain = State(
            p0,
            p1,
            mover,
            ply_new,
            (),
            ONGOING,
            reserve0=reserve0,
            reserve1=reserve1,
            chain_cell=dest,
        )
        if _compute_actions(compiled, probe_chain):
            chain_new = dest
    if compiled.mode == "tempo":
        m_spec = compiled.specs[mover]
        kinds = getattr(compiled, "action_kinds", {"place", "move"})
        phase_now = int(getattr(state, "phase", 0) or 0)
        phase_plies_now = int(getattr(state, "phase_plies", 0) or 0)
        is_placement = action < compiled.n
        next_turn = 1 - mover
        stage_new = 0
        if is_placement:
            probe_move = State(
                p0,
                p1,
                mover,
                ply_new,
                (),
                ONGOING,
                actions_left=0,
                phase=phase_now,
                phase_plies=phase_plies_now,
                tempo_stage=1,
            )
            own2, opp2, _occ2, empty2 = _boards(compiled, probe_move)
            has_moves = bool(
                "move" in kinds
                and m_spec.movement is not None
                and _move_actions(compiled, m_spec, own2, opp2, empty2, mover)
            )
            if has_moves:
                next_turn = mover
                stage_new = 1
        key = position_key(
            compiled,
            p0,
            p1,
            next_turn,
            0,
            phase_now,
            phase_plies_now,
            tempo_stage=stage_new,
        )
        history_new = state.history + (key,)
        immediate: int | None = None
        if compiled.objective_plan.get(mover):
            mover_board = p0 if mover == 0 else p1
            if _has_win(
                compiled,
                mover_board,
                mover,
                full_p0=p0,
                full_p1=p1,
                phase=phase_now,
            ):
                immediate = (1 - mover) if m_spec.misere else mover
        result = _make_result(
            compiled,
            p0,
            p1,
            next_turn,
            ply_new,
            history_new,
            mover,
            immediate,
            actions_left=0,
            phase=phase_now,
            phase_plies=phase_plies_now,
            tempo_stage=stage_new,
        )
        return State(
            p0,
            p1,
            next_turn,
            ply_new,
            history_new,
            result,
            actions_left=0,
            phase=phase_now,
            phase_plies=phase_plies_now,
            tempo_stage=stage_new,
        )
    if compiled.action_points > 1:
        current_left = state.actions_left if state.actions_left > 0 else compiled.action_points
        left_after = current_left - 1
        if left_after > 0:
            next_turn = mover
            actions_new = left_after
        else:
            next_turn = 1 - mover
            actions_new = compiled.action_points
    else:
        next_turn = 1 - mover
        actions_new = 0
    if chain_new >= 0:
        next_turn = mover
        actions_new = 0
    key = position_key(
        compiled, p0, p1, next_turn, actions_new,
        reserve0=reserve0, reserve1=reserve1, chain_cell=chain_new,
    )
    history_new = state.history + (key,)

    immediate: int | None = None
    mover_spec = compiled.specs[mover]
    if compiled.objective_plan.get(mover):
        mover_board = p0 if mover == 0 else p1
        if _has_win(
            compiled,
            mover_board,
            mover,
            full_p0=p0,
            full_p1=p1,
            phase=int(getattr(state, "phase", 0) or 0),
        ):
            immediate = (1 - mover) if mover_spec.misere else mover

    result = _make_result(
        compiled,
        p0,
        p1,
        next_turn,
        ply_new,
        history_new,
        mover,
        immediate,
        actions_left=actions_new,
        phase=int(getattr(state, "phase", 0) or 0),
        phase_plies=int(getattr(state, "phase_plies", 0) or 0),
        reserve0=reserve0,
        reserve1=reserve1,
        chain_cell=chain_new,
    )
    before_opp_stones = (
        state.p1.bit_count() if mover == 0 else state.p0.bit_count()
    )
    after_opp_stones = (p1.bit_count() if mover == 0 else p0.bit_count())
    phase_new, phase_plies_new, result = _phase_after_action(
        compiled,
        p0,
        p1,
        (),
        (),
        mover,
        next_turn,
        ply_new,
        int(getattr(state, "phase", 0) or 0),
        int(getattr(state, "phase_plies", 0) or 0),
        result,
        after_opp_stones < before_opp_stones,
    )
    if int(getattr(compiled, "phase_count", 1) or 1) > 1 and history_new:
        history_new = history_new[:-1] + (
            position_key(
                compiled,
                p0,
                p1,
                next_turn,
                actions_new,
                phase_new,
                phase_plies_new,
                reserve0=reserve0,
                reserve1=reserve1,
                chain_cell=chain_new,
            ),
        )
    if result != ONGOING:
        chain_new = -1
    return State(
        p0,
        p1,
        next_turn,
        ply_new,
        history_new,
        result,
        actions_left=actions_new if result == ONGOING else 0,
        phase=phase_new,
        phase_plies=phase_plies_new,
        reserve0=reserve0,
        reserve1=reserve1,
        chain_cell=chain_new,
    )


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
        actions_init = compiled.action_points if compiled.action_points > 1 else 0
        res0_init = _initial_piece_resources(compiled, 0)
        res1_init = _initial_piece_resources(compiled, 1)
        reserve0_init, reserve1_init = (
            compiled.reserve_initial if compiled.reserve_enabled else (0, 0)
        )
        st = State(
            p0,
            p1,
            0,
            0,
            (),
            result,
            pieces0_t,
            pieces1_t,
            actions_left=actions_init,
            resources0=res0_init,
            resources1=res1_init,
            reserve0=reserve0_init,
            reserve1=reserve1_init,
        )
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
            st = State(
                p0,
                p1,
                0,
                0,
                (),
                result,
                pieces0_t,
                pieces1_t,
                actions_left=actions_init if result == ONGOING else 0,
                resources0=res0_init,
                resources1=res1_init,
                reserve0=reserve0_init,
                reserve1=reserve1_init,
            )
        return st
    p0, p1 = _program_initial_bitboards(compiled)
    actions_init = compiled.action_points if compiled.action_points > 1 else 0
    reserve0_init, reserve1_init = (
        compiled.reserve_initial if compiled.reserve_enabled else (0, 0)
    )
    key0 = position_key(
        compiled, p0, p1, 0, actions_init,
        reserve0=reserve0_init, reserve1=reserve1_init,
    )
    st = State(
        p0, p1, 0, 0, (key0,), ONGOING,
        actions_left=actions_init,
        reserve0=reserve0_init,
        reserve1=reserve1_init,
    )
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
        st = State(
            st.p0,
            st.p1,
            st.turn,
            st.ply,
            st.history,
            result,
            actions_left=0,
            reserve0=st.reserve0,
            reserve1=st.reserve1,
        )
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
