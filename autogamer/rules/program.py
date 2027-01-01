"""Canonical rule-program IR, validation, compilation and runtime primitives.

A rule program is a modular, expression-based description of a game: board and
setup, player abilities, action templates, event triggers with conditions and
effects, objective expressions, legality conditions, scoring expressions and
termination rules.  The canonical program is hashable and versioned.

The canonical program (including canonicalized expressions) is hashable and
versioned.  Objective/legality expressions compile to the small bytecode VM in
``expr.py``.  The engine keeps fast paths for the common objective primitives,
while generic expressions and conditions run through the VM.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import geometry
from .expr import (
    EXPR_SCHEMA_VERSION,
    canonical_expr,
    compile_expr,
    expr_json,
    run_bytecode,
    validate_expr,
)

IR_SCHEMA = "autogamer.rule-ir"
IR_SCHEMA_VERSION = 2

_EDGE_NAMES = ("top", "bottom", "left", "right")

_COMPILE_CACHE: dict[str, list[list[Any]]] = {}


def compile_expr_cached(expr: dict[str, Any]) -> list[list[Any]]:
    canon = canonical_expr(expr)
    key = expr_json(canon)
    code = _COMPILE_CACHE.get(key)
    if code is None:
        code = compile_expr(canon)
        if len(_COMPILE_CACHE) < 4096:
            _COMPILE_CACHE[key] = code
    return code


# ---------------------------------------------------------------------------
# Piece royal/check helpers (shared by engine and expression runtime)
# ---------------------------------------------------------------------------


def piece_royal_mask(compiled: Any, player: int, pieces0, pieces1) -> int:
    pieces = pieces0 if player == 0 else pieces1
    royal = getattr(compiled, "piece_royal", ())
    mask = 0
    for t, is_royal in enumerate(royal):
        if is_royal and t < len(pieces):
            mask |= int(pieces[t])
    return mask


def piece_royal_count(compiled: Any, player: int, pieces0, pieces1) -> int:
    return piece_royal_mask(compiled, player, pieces0, pieces1).bit_count()


def piece_royal_attacked(compiled: Any, player: int, pieces0, pieces1) -> bool:
    """True if opponent's piece patterns can capture the player's royal piece."""
    if not getattr(compiled, "piece_mode", False):
        return False
    royal_mask = piece_royal_mask(compiled, player, pieces0, pieces1)
    if royal_mask == 0:
        return False
    attacker = 1 - player
    opp_pieces = pieces0 if attacker == 0 else pieces1
    own_pieces = pieces1 if attacker == 0 else pieces0
    board0 = 0
    for bb in pieces0:
        board0 |= int(bb)
    board1 = 0
    for bb in pieces1:
        board1 |= int(bb)
    own_board = board0 if player == 0 else board1
    opp_board = board1 if player == 0 else board0
    occupied = own_board | opp_board
    leapers_p = compiled.piece_leapers[attacker]
    rays_p = compiled.piece_rays[attacker]
    for t, own in enumerate(opp_pieces):
        bits = int(own)
        while bits:
            lsb = bits & -bits
            src = lsb.bit_length() - 1
            bits ^= lsb
            for dst, _allow_empty, allow_capture, disp, _push in leapers_p[t][src]:
                if disp == "none" and allow_capture and (royal_mask & (1 << dst)):
                    return True
            for cells, _allow_empty, allow_capture, disp, _push_cells in rays_p[t][src]:
                for dst in cells:
                    bit = 1 << dst
                    if occupied & bit:
                        if disp == "none" and (royal_mask & bit) and allow_capture:
                            return True
                        break
    return False


# ---------------------------------------------------------------------------
# Runtime primitive provider
# ---------------------------------------------------------------------------


def _cell_on_edge(cell: int, w: int, h: int, edge: str) -> bool:
    x, y = cell % w, cell // w
    if edge == "top":
        return y == 0
    if edge == "bottom":
        return y == h - 1
    if edge == "left":
        return x == 0
    if edge == "right":
        return x == w - 1
    raise ValueError(f"unknown edge {edge!r}")


def _edge_cells(w: int, h: int, edge: str) -> list[int]:
    if edge == "top":
        return list(range(w))
    if edge == "bottom":
        return [(h - 1) * w + x for x in range(w)]
    if edge == "left":
        return [y * w for y in range(h)]
    if edge == "right":
        return [y * w + (w - 1) for y in range(h)]
    raise ValueError(f"unknown edge {edge!r}")


class ProgramRuntime:
    """Evaluate expression bytecode against a fixed board/state snapshot."""

    def __init__(
        self,
        compiled: Any,
        state: Any | None = None,
        *,
        p0: int | None = None,
        p1: int | None = None,
        pieces0: tuple[int, ...] | None = None,
        pieces1: tuple[int, ...] | None = None,
        player: int | None = None,
        turn: int | None = None,
        ply: int | None = None,
    ):
        self.compiled = compiled
        self.state = state
        if state is not None:
            self.p0 = int(state.p0)
            self.p1 = int(state.p1)
            self.pieces0 = tuple(state.pieces0)
            self.pieces1 = tuple(state.pieces1)
            self.turn = int(state.turn) if turn is None else int(turn)
            self.ply = int(state.ply) if ply is None else int(ply)
        else:
            self.p0 = int(p0 or 0)
            self.p1 = int(p1 or 0)
            self.pieces0 = tuple(pieces0 or ())
            self.pieces1 = tuple(pieces1 or ())
            self.turn = int(turn) if turn is not None else int(player or 0)
            self.ply = int(ply or 0)
        self.player = int(player) if player is not None else self.turn
        self._mask_cache: dict[tuple[Any, ...], tuple[int, ...]] = {}

    def env(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        env: dict[str, Any] = {
            "player": self.player,
            "mover": self.turn,
            "opponent": 1 - self.player,
            "turn": self.turn,
            "ply": self.ply,
        }
        if extra:
            env.update(extra)
        return env

    def eval_code(self, code: list[list[Any]], env: dict[str, Any] | None = None) -> Any:
        return run_bytecode(code, self.env(env), self)

    def eval_expr(self, expr: dict[str, Any], env: dict[str, Any] | None = None) -> Any:
        return self.eval_code(compile_expr_cached(expr), env)

    def _board(self, player: int) -> int:
        return self.p0 if int(player) == 0 else self.p1

    def _pieces(self, player: int) -> tuple[int, ...]:
        return self.pieces0 if int(player) == 0 else self.pieces1

    def domain(self, name: str, env: dict[str, Any]) -> list[int]:
        if name == "cells":
            mask = int(self.compiled.unblocked_mask)
        elif name == "empty_cells":
            mask = int(self.compiled.unblocked_mask) & ~(self.p0 | self.p1)
        elif name == "own_cells":
            mask = self._board(int(env.get("player", self.player))) & int(self.compiled.unblocked_mask)
        elif name == "opp_cells":
            mask = self._board(1 - int(env.get("player", self.player))) & int(self.compiled.unblocked_mask)
        elif name == "occupied_cells":
            mask = (self.p0 | self.p1) & int(self.compiled.unblocked_mask)
        else:
            raise ValueError(f"unknown domain {name!r}")
        out: list[int] = []
        while mask:
            lsb = mask & -mask
            out.append(lsb.bit_length() - 1)
            mask ^= lsb
        return out

    def _line_masks(self, k: int, directions: tuple[str, ...]) -> tuple[int, ...]:
        key = (int(k), tuple(sorted(directions)))
        masks = self._mask_cache.get(key)
        if masks is None:
            topo = getattr(self.compiled, "topology_obj", None)
            if topo is not None:
                masks = topo.line_window_masks(int(k), key[1])
            else:
                blocked = (self.compiled.program.get("board") or {}).get("blocked", [])
                masks = geometry.line_window_masks_wh(
                    self.compiled.w, self.compiled.h, blocked, int(k), key[1]
                )
            self._mask_cache[key] = masks
        return masks

    def _connect(self, player: int, source: str, target: str) -> bool:
        w, h = self.compiled.w, self.compiled.h
        board = self._board(player)
        if board == 0:
            return False
        topo = getattr(self.compiled, "topology_obj", None)
        custom_sets = getattr(self.compiled, "connect_custom", None)
        default_pair = ("top", "bottom") if int(player) == 0 else ("left", "right")
        raw_players = (self.compiled.program.get("players") or [])
        raw_spec = raw_players[int(player)] if int(player) < len(raw_players) else {}
        if (
            custom_sets is not None
            and (source, target) == default_pair
            and (raw_spec.get("connect_from") is not None or raw_spec.get("connect_to") is not None)
        ):
            starts, targets = custom_sets[int(player)]
            return geometry.has_connection_cells(
                board, list(starts), list(targets), self.compiled.ortho_nbrs
            )
        seen = 0
        stack = [c for c in _edge_cells(w, h, source) if board & (1 << c)]
        while stack:
            c = stack.pop()
            bit = 1 << c
            if seen & bit:
                continue
            seen |= bit
            if _cell_on_edge(c, w, h, target):
                return True
            for nb in self.compiled.ortho_nbrs[c]:
                nb_bit = 1 << nb
                if (board & nb_bit) and not (seen & nb_bit):
                    stack.append(nb)
        return False

    def _ring(self, player: int) -> bool:
        """Player stones enclose at least one unblocked non-player point."""
        board = self._board(player)
        if board == 0:
            return False
        w, h, n = self.compiled.w, self.compiled.h, self.compiled.n
        topo = getattr(self.compiled, "topology_obj", None)
        if topo is not None:
            boundary = set(topo.edge_cells("top")) | set(topo.edge_cells("bottom"))
            boundary |= set(topo.edge_cells("left")) | set(topo.edge_cells("right"))
        else:
            boundary = set(range(w))
            boundary |= {(h - 1) * w + x for x in range(w)}
            boundary |= {y * w for y in range(h)}
            boundary |= {y * w + (w - 1) for y in range(h)}
        seen = 0
        stack = []
        for c in boundary:
            bit = 1 << c
            if not (board & bit) and not (seen & bit):
                seen |= bit
                stack.append(c)
        while stack:
            c = stack.pop()
            for nb in self.compiled.ortho_nbrs[c]:
                bit = 1 << nb
                if not (board & bit) and not (seen & bit):
                    seen |= bit
                    stack.append(nb)
        enclosed = (int(self.compiled.unblocked_mask) & ~board & ~seen) & ((1 << n) - 1)
        return enclosed != 0

    def _area_score(self, player: int) -> int:
        p0, p1 = self.p0, self.p1
        own = p0 if int(player) == 0 else p1
        opp = p1 if int(player) == 0 else p0
        score = own.bit_count()
        remaining = int(self.compiled.unblocked_mask) & ~(p0 | p1)
        while remaining:
            lsb = remaining & -remaining
            start = lsb.bit_length() - 1
            stack = [start]
            region = 0
            touches_own = False
            touches_opp = False
            while stack:
                cell = stack.pop()
                bit = 1 << cell
                if not (remaining & bit):
                    continue
                remaining &= ~bit
                region |= bit
                for nb in self.compiled.ortho_nbrs[cell]:
                    nbit = 1 << nb
                    if own & nbit:
                        touches_own = True
                    elif opp & nbit:
                        touches_opp = True
                    elif remaining & nbit:
                        stack.append(nb)
            if touches_own and not touches_opp:
                score += region.bit_count()
        return score

    def _has_legal_move(self, player: int) -> bool:
        from autogamer.engine.game import ONGOING, State, legal_actions

        st = State(
            self.p0,
            self.p1,
            int(player),
            0,
            (),
            ONGOING,
            self.pieces0,
            self.pieces1,
        )
        try:
            return bool(legal_actions(self.compiled, st))
        except Exception:
            return False

    def call(self, name: str, args: list[Any], env: dict[str, Any]) -> Any:
        c = self.compiled
        if name == "line":
            player, k, directions = int(args[0]), int(args[1]), tuple(str(d) for d in args[2])
            return geometry.has_line(self._board(player), self._line_masks(k, directions))
        if name == "group":
            player, k, diagonal = int(args[0]), int(args[1]), bool(args[2])
            nbrs = (
                c.king_nbrs
                if diagonal and getattr(c, "topology", "square") == "square"
                else c.ortho_nbrs
            )
            return geometry.has_group_adj(self._board(player), k, nbrs)
        if name == "connect":
            return self._connect(int(args[0]), str(args[1]), str(args[2]))
        if name == "ring":
            return self._ring(int(args[0]))
        if name == "stone_count":
            return self._board(int(args[0])).bit_count()
        if name == "piece_count":
            player, pid = int(args[0]), args[1]
            if c.piece_mode:
                try:
                    idx = c.piece_ids.index(str(pid))
                except ValueError:
                    return 0
                pieces = self._pieces(player)
                return int(pieces[idx]).bit_count() if idx < len(pieces) else 0
            return self._board(player).bit_count()
        if name == "area_score":
            return self._area_score(int(args[0]))
        if name == "royal_count":
            return piece_royal_count(c, int(args[0]), self.pieces0, self.pieces1)
        if name == "royal_attacked":
            return piece_royal_attacked(c, int(args[0]), self.pieces0, self.pieces1)
        if name == "has_legal_move":
            return self._has_legal_move(int(args[0]))
        if name == "cell_owner":
            cell = int(args[0])
            bit = 1 << cell
            if self.p0 & bit:
                return 0
            if self.p1 & bit:
                return 1
            return -1
        if name == "region_score":
            player = int(args[0])
            own = self._board(player)
            opp = self._board(1 - player)
            total = 0
            for mask in getattr(c, "region_masks", ()):
                mc = int(mask)
                own_n = (int(own) & mc).bit_count()
                opp_n = (int(opp) & mc).bit_count()
                if own_n > opp_n:
                    total += mc.bit_count()
            return total
        if name == "goal_cells":
            player = int(args[0])
            cells = [int(x) for x in (args[1] or [])]
            mode = str(args[2])
            k = int(args[3])
            board = self._board(player)
            owned = sum(1 for cell in cells if board & (1 << cell))
            if mode == "all":
                return bool(cells) and owned == len(cells)
            if mode == "any":
                return owned > 0
            if mode == "at_least":
                return owned >= max(1, k)
            return False
        if name == "cell_is_edge":
            return _cell_on_edge(int(args[0]), c.w, c.h, str(args[1]))
        if name == "opponent":
            return 1 - int(args[0])
        raise ValueError(f"unknown primitive {name!r}")


def _norm_expr_field(node: dict[str, Any], key: str) -> None:
    if node.get(key) is not None:
        node[key] = canonical_expr(node[key])


def _default_termination_for(p: dict[str, Any]) -> dict[str, Any]:
    from .program_modules import _default_termination

    return _default_termination(p.get("setup") or {}, p.get("players") or [])


def canonical_program(program: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a rule program (sort unordered collections, exprs)."""
    p = json.loads(json.dumps(program))
    p["schema"] = IR_SCHEMA
    p["version"] = IR_SCHEMA_VERSION
    board = p.get("board") or {}
    board["blocked"] = sorted(int(c) for c in board.get("blocked", []))
    topology = str(board.get("topology", "square") or "square").lower()
    if topology == "square":
        board.pop("topology", None)
        board.pop("edges", None)
    else:
        board["topology"] = topology
        if topology == "graph":
            edges = []
            for edge in board.get("edges") or []:
                if isinstance(edge, (list, tuple)) and len(edge) == 2:
                    a, b = int(edge[0]), int(edge[1])
                    edges.append([min(a, b), max(a, b)])
            board["edges"] = sorted({(a, b) for a, b in edges})
            board["edges"] = [[a, b] for a, b in board["edges"]]
        else:
            board.pop("edges", None)
    p["board"] = board
    setup = p.get("setup") or {}
    setup["initial_pieces"] = sorted(
        [[int(i[0]), int(i[1]), str(i[2])] for i in setup.get("initial_pieces", [])]
    )
    pieces_canon = []
    for piece in setup.get("pieces", []):
        pc = dict(piece)
        if pc.get("promotes_to") is not None:
            pc["promotes_to"] = str(pc["promotes_to"])
        if isinstance(pc.get("promotion_cells"), list):
            pc["promotion_cells"] = [
                sorted({int(c) for c in (part or [])})
                for part in pc["promotion_cells"][:2]
            ]
        pieces_canon.append(pc)
    setup["pieces"] = sorted(
        pieces_canon, key=lambda x: str(x.get("id", ""))
    )
    if isinstance(setup.get("regions"), list):
        setup["regions"] = sorted(
            sorted({int(c) for c in (region or [])})
            for region in setup["regions"]
        )
    if "chain_capture" in setup:
        setup["chain_capture"] = bool(setup.get("chain_capture"))
    if isinstance(setup.get("reserve"), dict):
        res = dict(setup["reserve"])
        init = list(res.get("initial") or [0, 0])
        while len(init) < 2:
            init.append(0)
        res["initial"] = [int(init[0]), int(init[1])]
        res["capture_to_reserve"] = bool(res.get("capture_to_reserve", False))
        if res.get("piece") is not None:
            res["piece"] = str(res["piece"])
        setup["reserve"] = res
    p["setup"] = setup
    players = p.get("players") or []
    for spec in players:
        if spec.get("expr") is not None:
            spec["expr"] = canonical_expr(spec["expr"])
        if isinstance(spec.get("directions"), list):
            spec["directions"] = sorted(set(spec["directions"]))
        if spec.get("win_type") == "goal" or spec.get("goal_cells") is not None:
            spec["goal_cells"] = sorted({int(c) for c in (spec.get("goal_cells") or [])})
            spec["goal_mode"] = str(spec.get("goal_mode", "all"))
        if spec.get("connect_from") is not None:
            spec["connect_from"] = sorted({int(c) for c in spec["connect_from"]})
        if spec.get("connect_to") is not None:
            spec["connect_to"] = sorted({int(c) for c in spec["connect_to"]})
        po = spec.get("phase_objectives")
        if isinstance(po, list):
            new_po = []
            for item in po:
                if not isinstance(item, dict):
                    new_po.append(item)
                    continue
                ps = dict(item)
                if ps.get("expr") is not None:
                    ps["expr"] = canonical_expr(ps["expr"])
                if isinstance(ps.get("directions"), list):
                    ps["directions"] = sorted(set(ps["directions"]))
                if ps.get("win_type") == "goal" or ps.get("goal_cells") is not None:
                    ps["goal_cells"] = sorted(
                        {int(c) for c in (ps.get("goal_cells") or [])}
                    )
                    ps["goal_mode"] = str(ps.get("goal_mode", "all"))
                if ps.get("connect_from") is not None:
                    ps["connect_from"] = sorted({int(c) for c in ps["connect_from"]})
                if ps.get("connect_to") is not None:
                    ps["connect_to"] = sorted({int(c) for c in ps["connect_to"]})
                new_po.append(ps)
            spec["phase_objectives"] = new_po
    p["players"] = players
    actions = p.get("actions") or []
    for a in actions:
        if isinstance(a.get("placement"), list):
            a["placement"] = sorted(set(a["placement"]))
        if isinstance(a.get("movement"), list):
            a["movement"] = sorted(set(a["movement"]))
    p["actions"] = sorted(actions, key=lambda a: json.dumps(a, sort_keys=True))
    triggers = p.get("triggers") or []
    for t in triggers:
        _norm_expr_field(t, "when")
        if isinstance(t.get("players"), list):
            t["players"] = sorted(int(x) for x in t["players"])
    p["triggers"] = sorted(triggers, key=lambda t: str(t.get("id", "")))
    objectives = p.get("objectives") or []
    for o in objectives:
        _norm_expr_field(o, "when")
    p["objectives"] = sorted(
        objectives, key=lambda o: (int(o.get("player", 0)), str(o.get("id", "")))
    )
    legality = p.get("legality") or []
    for l in legality:
        _norm_expr_field(l, "when")
    p["legality"] = sorted(legality, key=lambda l: str(l.get("id", "")))
    scoring = p.get("scoring") or []
    for s in scoring:
        _norm_expr_field(s, "value")
    p["scoring"] = sorted(scoring, key=lambda s: str(s.get("id", "")))
    termination = p.get("termination")
    if not isinstance(termination, dict) or not termination:
        termination = _default_termination_for(p)
    p["termination"] = {str(k): str(v) for k, v in sorted(termination.items())}
    return p


def program_json(program: dict[str, Any]) -> str:
    return json.dumps(canonical_program(program), sort_keys=True, separators=(",", ":"))


def program_hash(program: dict[str, Any]) -> str:
    payload = {
        "schema": IR_SCHEMA,
        "ir_version": IR_SCHEMA_VERSION,
        "expr_version": EXPR_SCHEMA_VERSION,
        "program": canonical_program(program),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def validate_program(program: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(program, dict):
        return ["program must be a JSON object"]
    if program.get("schema") != IR_SCHEMA:
        errors.append(f"unknown program schema {program.get('schema')!r}")
    if program.get("version") != IR_SCHEMA_VERSION:
        errors.append(f"unsupported program version {program.get('version')!r}")
    if not isinstance(program.get("board"), dict):
        errors.append("program needs board")
    if not isinstance(program.get("setup"), dict):
        errors.append("program needs setup")
    for i, o in enumerate(program.get("objectives") or []):
        if o.get("when") is None:
            errors.append(f"objective {i} has no when expression")
        else:
            errors.extend(f"objective {i}: {e}" for e in validate_expr(o["when"]))
    for i, l in enumerate(program.get("legality") or []):
        if l.get("when") is None:
            errors.append(f"legality {i} has no when expression")
        else:
            errors.extend(f"legality {i}: {e}" for e in validate_expr(l["when"]))
    for i, t in enumerate(program.get("triggers") or []):
        if t.get("when") is not None:
            errors.extend(f"trigger {i}: {e}" for e in validate_expr(t["when"]))
    for i, s in enumerate(program.get("scoring") or []):
        if s.get("value") is not None:
            errors.extend(f"scoring {i}: {e}" for e in validate_expr(s["value"]))
    for i, spec in enumerate(program.get("players") or []):
        if spec.get("expr") is not None:
            errors.extend(f"player {i} expr: {e}" for e in validate_expr(spec["expr"]))
    return errors


def compile_program(program: dict[str, Any]) -> dict[str, Any]:
    """Compile all expressions in a program into canonical bytecode plans."""
    errors = validate_program(program)
    if errors:
        raise ValueError("invalid rule program: " + "; ".join(errors))
    p = canonical_program(program)
    mechanics = mechanics_plan_from_program(p)
    plan: dict[str, Any] = {
        "schema": IR_SCHEMA,
        "version": IR_SCHEMA_VERSION,
        "program_hash": program_hash(p),
        "objectives": [],
        "legality": [],
        "triggers": [],
        "scoring": [],
        "actions": p["actions"],
        "mechanics": mechanics,
        "termination": p.get("termination") or {},
    }
    for o in p["objectives"]:
        oentry = {
            "id": o.get("id"),
            "player": o.get("player"),
            "outcome": o.get("outcome", "win"),
            "code": compile_expr_cached(o["when"]),
        }
        if o.get("phase") is not None:
            oentry["phase"] = int(o.get("phase", 0) or 0)
        plan["objectives"].append(oentry)
    for l in p["legality"]:
        plan["legality"].append(
            {"id": l.get("id"), "applies_to": l.get("applies_to"), "code": compile_expr_cached(l["when"])}
        )
    for t in p["triggers"]:
        entry = {
            "id": t.get("id"),
            "event": t.get("event"),
            "effects": t.get("effects", []),
        }
        if t.get("when") is not None:
            entry["when_code"] = compile_expr_cached(t["when"])
        if t.get("players") is not None:
            entry["players"] = t.get("players")
        plan["triggers"].append(entry)
    for s in p["scoring"]:
        plan["scoring"].append(
            {"id": s.get("id"), "player": s.get("player"), "code": compile_expr_cached(s["value"])}
        )
    return plan


def mechanics_plan_from_program(program: dict[str, Any]) -> dict[str, Any]:
    """Derive engine mechanic switches and compiled legality checks from triggers."""
    p = canonical_program(program)
    capture_effect: list[str | None] = [None, None]
    ko_rule = "none"
    allow_suicide = False
    passes_to_end = 2
    pie_swap = False
    phase_unlock = False
    for t in p.get("triggers", []):
        tid = str(t.get("id", ""))
        effects = t.get("effects", [])
        names = [e.get("effect") for e in effects]
        if tid == "pie_swap" or "swap_sides" in names:
            pie_swap = True
        if tid == "phase_placement_then_movement" or "unlock_movement_when_no_placement" in names:
            phase_unlock = True
        for e in effects:
            name = e.get("effect")
            if name == "replace_destination_piece":
                kind = "replacement"
            elif name == "remove_bracketed_run":
                kind = "custodian"
            elif name == "flip_bracketed_run":
                kind = "flip"
            else:
                kind = None
            if kind is not None:
                for pl in t.get("players", [0, 1]):
                    if int(pl) in (0, 1):
                        capture_effect[int(pl)] = kind
            if name == "forbid_repeated_position":
                ko_rule = str(e.get("rule", ko_rule))
            elif name == "remove_own_zero_liberty_group":
                allow_suicide = bool(e.get("allowed", allow_suicide))
            elif name == "increment_pass_counter":
                passes_to_end = int(e.get("passes_to_end", passes_to_end))
    legality = []
    for l in p.get("legality", []):
        entry = {
            "id": l.get("id"),
            "applies_to": l.get("applies_to"),
            "code": compile_expr_cached(l["when"]),
        }
        legality.append(entry)
    return {
        "capture_effect": capture_effect,
        "ko_rule": ko_rule,
        "allow_suicide": allow_suicide,
        "passes_to_end": passes_to_end,
        "pie_swap": pie_swap,
        "phase_unlock": phase_unlock,
        "legality": legality,
    }


def objective_plan_from_program(program: dict[str, Any]) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Return per-player immediate-objective bytecode and fast-path descriptors."""
    p = canonical_program(program)
    per_player: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    fast: dict[str, Any] = {}
    has_phase = any(o.get("phase") is not None for o in p["objectives"])
    for o in p["objectives"]:
        pl = o.get("player")
        if pl not in (0, 1):
            continue
        if o.get("outcome", "win") != "win":
            continue
        when = o["when"]
        code = compile_expr_cached(when)
        entry: dict[str, Any] = {
            "id": o.get("id"),
            "code": code,
            "expr": when,
            "phase": int(o.get("phase", 0) or 0),
        }
        per_player[pl].append(entry)
        if not has_phase and pl not in fast:
            fast_expr = _fast_from_expr(when)
            if fast_expr is not None:
                fast[pl] = fast_expr
    return per_player, fast


def _fast_from_expr(expr: dict[str, Any]) -> dict[str, Any] | None:
    op = expr.get("op")
    args = expr.get("args", [])
    if op == "line" and len(args) == 3:
        pl, k, dirs = args
        if pl.get("op") == "const" and k.get("op") == "const" and dirs.get("op") == "const":
            return {
                "kind": "line",
                "player": int(pl["value"]),
                "k": int(k["value"]),
                "directions": tuple(dirs["value"]),
            }
    if op == "group" and len(args) == 3:
        pl, k, diag = args
        if pl.get("op") == "const" and k.get("op") == "const" and diag.get("op") == "const":
            return {
                "kind": "group",
                "player": int(pl["value"]),
                "k": int(k["value"]),
                "diagonal": bool(diag["value"]),
            }
    if op == "connect" and len(args) == 3:
        pl, src, tgt = args
        if all(a.get("op") == "const" for a in (pl, src, tgt)):
            return {
                "kind": "connect",
                "player": int(pl["value"]),
                "source": str(src["value"]),
                "target": str(tgt["value"]),
            }
    if op == "goal_cells" and len(args) == 4:
        pl, cells, mode, k = args
        if all(a.get("op") == "const" for a in (pl, cells, mode, k)):
            return {
                "kind": "goal",
                "player": int(pl["value"]),
                "cells": tuple(int(c) for c in (cells.get("value") or [])),
                "mode": str(mode.get("value", "all")),
                "k": int(k.get("value", 0)),
            }
    return None


__all__ = [
    "IR_SCHEMA",
    "IR_SCHEMA_VERSION",
    "ProgramRuntime",
    "canonical_program",
    "compile_expr_cached",
    "compile_program",
    "mechanics_plan_from_program",
    "objective_plan_from_program",
    "piece_royal_attacked",
    "piece_royal_count",
    "piece_royal_mask",
    "program_hash",
    "program_json",
    "validate_program",
]
