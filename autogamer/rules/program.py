"""Canonical rule-program IR, compatibility conversion, and runtime primitives.

``program_from_ruleset`` desugars the legacy :class:`Ruleset` record into a
modular, expression-based rule program: board/setup, player abilities, action
templates, event triggers with condition/effects, objective expressions,
legality conditions and scoring expressions.  ``ruleset_from_program`` is the
reverse compatibility path for the legacy subset.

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
    call,
    canonical_expr,
    compile_expr,
    const,
    expr_json,
    not_,
    run_bytecode,
    validate_expr,
    var,
)
from .schema import (
    DIRECTIONS,
    PlayerRules,
    Ruleset,
    effective_player_rules,
    normalize,
    piece_def_from_dict,
    piece_def_to_dict,
    player_rules_from_dict,
    player_rules_to_dict,
)

IR_SCHEMA = "autogamer.rule-ir"
IR_SCHEMA_VERSION = 1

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
            for dst, _allow_empty, allow_capture in leapers_p[t][src]:
                if allow_capture and (royal_mask & (1 << dst)):
                    return True
            for cells, _allow_empty, allow_capture in rays_p[t][src]:
                for dst in cells:
                    bit = 1 << dst
                    if occupied & bit:
                        if (royal_mask & bit) and allow_capture:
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
            spec = PlayerRules(win_type="line", k=int(k), directions=key[1])
            masks = geometry.line_window_masks(self.compiled.rs, spec)
            self._mask_cache[key] = masks
        return masks

    def _connect(self, player: int, source: str, target: str) -> bool:
        w, h = self.compiled.w, self.compiled.h
        board = self._board(player)
        if board == 0:
            return False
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
            return geometry.has_group(self._board(player), k, c.w, c.h, diagonal)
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
        if name == "cell_is_edge":
            return _cell_on_edge(int(args[0]), c.w, c.h, str(args[1]))
        if name == "opponent":
            return 1 - int(args[0])
        raise ValueError(f"unknown primitive {name!r}")


# ---------------------------------------------------------------------------
# Program construction from legacy Ruleset records
# ---------------------------------------------------------------------------


def _spec_dict(spec: PlayerRules) -> dict[str, Any]:
    out = {
        "win_type": spec.win_type,
        "k": int(spec.k),
        "directions": list(spec.directions),
        "group_diagonal": bool(spec.group_diagonal),
        "misere": bool(spec.misere),
        "placement": spec.placement,
        "movement": spec.movement,
        "capture": spec.capture,
    }
    if spec.expr is not None:
        out["expr"] = canonical_expr(spec.expr)
    return out


def _objective_expr_for(rs: Ruleset, player: int, spec: PlayerRules) -> dict[str, Any] | None:
    wt = spec.win_type
    if wt == "line":
        return call("line", const(player), const(int(spec.k)), const(list(spec.directions)))
    if wt == "group":
        return call("group", const(player), const(int(spec.k)), const(bool(spec.group_diagonal)))
    if wt == "connect":
        src, tgt = ("top", "bottom") if player == 0 else ("left", "right")
        return call("connect", const(player), const(src), const(tgt))
    if wt == "expr":
        return canonical_expr(spec.expr) if spec.expr is not None else None
    if wt == "royal":
        return call("eq", call("royal_count", const(player)), const(1))
    return None


def program_from_ruleset(rs: Ruleset) -> dict[str, Any]:
    rs = normalize(rs)
    specs = (effective_player_rules(rs, 0), effective_player_rules(rs, 1))
    setup: dict[str, Any] = {
        "mode": rs.mode,
        "initial": rs.initial,
        "pie_rule": bool(rs.pie_rule),
        "max_turns": int(rs.max_turns),
        "repetition_limit": rs.repetition_limit,
        "pieces": [piece_def_to_dict(p) for p in rs.pieces],
        "initial_pieces": [[int(pl), int(cell), str(pid)] for pl, cell, pid in rs.initial_pieces],
        "komi": float(rs.komi),
        "ko_rule": rs.ko_rule,
        "allow_suicide": bool(rs.allow_suicide),
        "passes_to_end": int(rs.passes_to_end),
        "royal_check": bool(rs.royal_check),
    }

    triggers: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    legality: list[dict[str, Any]] = []
    objectives: list[dict[str, Any]] = []
    scoring: list[dict[str, Any]] = []

    if rs.mode == "go":
        actions.append({"kind": "place", "target": "empty"})
        actions.append({"kind": "pass"})
        triggers.append(
            {
                "id": "go_capture",
                "event": "after_place",
                "when": const(True),
                "effects": [{"effect": "remove_zero_liberty_opponent_groups"}],
            }
        )
        triggers.append(
            {
                "id": "go_suicide",
                "event": "after_place",
                "when": const(True),
                "effects": [
                    {
                        "effect": "remove_own_zero_liberty_group",
                        "allowed": bool(rs.allow_suicide),
                    }
                ],
            }
        )
        triggers.append(
            {
                "id": "go_ko",
                "event": "before_place",
                "when": const(True),
                "effects": [{"effect": "forbid_repeated_position", "rule": rs.ko_rule}],
            }
        )
        triggers.append(
            {
                "id": "go_pass",
                "event": "on_action",
                "when": const(True),
                "effects": [
                    {
                        "effect": "increment_pass_counter",
                        "passes_to_end": int(rs.passes_to_end),
                    }
                ],
            }
        )
    elif rs.mode == "pieces":
        actions.append({"kind": "move", "source": "own_piece", "target": "move_pattern"})
        triggers.append(
            {
                "id": "piece_capture",
                "event": "after_move",
                "when": const(True),
                "effects": [{"effect": "remove_destination_opponent_piece"}],
            }
        )
        if any(p.royal for p in rs.pieces):
            triggers.append(
                {
                    "id": "piece_royal_capture",
                    "event": "after_move",
                    "when": const(True),
                    "effects": [{"effect": "royal_capture_wins"}],
                }
            )
        if rs.royal_check:
            triggers.append(
                {
                    "id": "royal_safety",
                    "event": "before_action",
                    "when": not_(call("royal_attacked", var("player"))),
                    "effects": [{"effect": "forbid_action"}],
                }
            )
            triggers.append(
                {
                    "id": "checkmate",
                    "event": "after_action",
                    "when": call(
                        "and",
                        call("royal_attacked", var("opponent")),
                        not_(call("has_legal_move", var("opponent"))),
                    ),
                    "effects": [{"effect": "declare_mover_win"}],
                }
            )
            legality.append(
                {
                    "id": "royal_safety",
                    "applies_to": "mover",
                    "when": not_(call("royal_attacked", var("player"))),
                }
            )
    else:
        if rs.mode in ("place", "both", "place_then_move"):
            if any(s.placement is not None for s in specs):
                actions.append(
                    {
                        "kind": "place",
                        "placement": sorted({s.placement for s in specs if s.placement is not None}),
                    }
                )
        if rs.mode in ("move", "both", "place_then_move"):
            if any(s.movement is not None for s in specs):
                actions.append(
                    {
                        "kind": "move",
                        "movement": sorted({s.movement for s in specs if s.movement is not None}),
                    }
                )
        if rs.pie_rule:
            actions.append({"kind": "swap", "condition": "pie_rule"})
            triggers.append(
                {
                    "id": "pie_swap",
                    "event": "on_turn_start",
                    "when": const(True),
                    "effects": [{"effect": "swap_sides"}],
                }
            )
        captures: dict[str, list[int]] = {}
        for pl, spec in enumerate(specs):
            if spec.capture:
                captures.setdefault(spec.capture, []).append(pl)
        for kind, players in sorted(captures.items()):
            effect_name = {
                "replacement": "replace_destination_piece",
                "custodian": "remove_bracketed_run",
                "flip": "flip_bracketed_run",
            }.get(kind, f"capture_{kind}")
            triggers.append(
                {
                    "id": f"capture_{kind}",
                    "event": "after_action",
                    "players": players,
                    "when": const(True),
                    "effects": [{"effect": effect_name}],
                }
            )
        if rs.mode == "place_then_move":
            triggers.append(
                {
                    "id": "phase_placement_then_movement",
                    "event": "on_turn_start",
                    "when": const(True),
                    "effects": [{"effect": "unlock_movement_when_no_placement"}],
                }
            )

    for pl, spec in enumerate(specs):
        expr = _objective_expr_for(rs, pl, spec)
        if spec.win_type == "expr":
            if expr is not None:
                objectives.append(
                    {
                        "id": f"constructor_{pl}",
                        "player": pl,
                        "when": expr,
                        "outcome": "win",
                    }
                )
        elif spec.win_type in ("line", "group", "connect"):
            assert expr is not None
            objectives.append(
                {
                    "id": f"pattern_{pl}",
                    "player": pl,
                    "when": expr,
                    "outcome": "win",
                }
            )
        elif spec.win_type == "royal":
            objectives.append(
                {
                    "id": f"royal_capture_{pl}",
                    "player": pl,
                    "when": call("eq", call("royal_count", const(1 - pl)), const(0)),
                    "outcome": "win",
                }
            )
    if rs.mode == "pieces" and any(p.royal for p in rs.pieces):
        for pl, spec in enumerate(specs):
            if spec.win_type != "royal":
                objectives.append(
                    {
                        "id": f"royal_capture_{pl}",
                        "player": pl,
                        "when": call("eq", call("royal_count", const(1 - pl)), const(0)),
                        "outcome": "win",
                    }
                )

    # Scoring expressions (majority or Go area scoring / fallback).
    if rs.win_type == "majority" or rs.mode == "go":
        for pl in (0, 1):
            if rs.mode == "go":
                value = call("area_score", const(pl))
                if pl == 1 and rs.komi:
                    value = {"op": "add", "args": [value, const(float(rs.komi))]}
            else:
                value = call("stone_count", const(pl))
            scoring.append({"id": f"score_{pl}", "player": pl, "value": value})

    program = {
        "schema": IR_SCHEMA,
        "version": IR_SCHEMA_VERSION,
        "board": {
            "width": int(rs.width),
            "height": int(rs.height),
            "blocked": [int(c) for c in rs.blocked],
        },
        "setup": setup,
        "players": [_spec_dict(s) for s in specs],
        "actions": actions,
        "triggers": triggers,
        "objectives": objectives,
        "legality": legality,
        "scoring": scoring,
    }
    return canonical_program(program)


def _norm_expr_field(node: dict[str, Any], key: str) -> None:
    if node.get(key) is not None:
        node[key] = canonical_expr(node[key])


def canonical_program(program: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a rule program (sort unordered collections, exprs)."""
    p = json.loads(json.dumps(program))
    p["schema"] = IR_SCHEMA
    p["version"] = IR_SCHEMA_VERSION
    board = p.get("board") or {}
    board["blocked"] = sorted(int(c) for c in board.get("blocked", []))
    p["board"] = board
    setup = p.get("setup") or {}
    setup["initial_pieces"] = sorted(
        [[int(i[0]), int(i[1]), str(i[2])] for i in setup.get("initial_pieces", [])]
    )
    setup["pieces"] = sorted(
        setup.get("pieces", []), key=lambda x: str(x.get("id", ""))
    )
    p["setup"] = setup
    players = p.get("players") or []
    for spec in players:
        if spec.get("expr") is not None:
            spec["expr"] = canonical_expr(spec["expr"])
        if isinstance(spec.get("directions"), list):
            spec["directions"] = sorted(set(spec["directions"]))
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
    plan: dict[str, Any] = {
        "schema": IR_SCHEMA,
        "version": IR_SCHEMA_VERSION,
        "program_hash": program_hash(p),
        "objectives": [],
        "legality": [],
        "triggers": [],
        "scoring": [],
        "actions": p["actions"],
    }
    for o in p["objectives"]:
        plan["objectives"].append(
            {
                "id": o.get("id"),
                "player": o.get("player"),
                "outcome": o.get("outcome", "win"),
                "code": compile_expr_cached(o["when"]),
            }
        )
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
    for o in p["objectives"]:
        pl = o.get("player")
        if pl not in (0, 1):
            continue
        if o.get("outcome", "win") != "win":
            continue
        when = o["when"]
        code = compile_expr_cached(when)
        per_player[pl].append({"id": o.get("id"), "code": code, "expr": when})
        if pl not in fast:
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
    return None


def ruleset_from_program(program: dict[str, Any]) -> Ruleset:
    """Compatibility layer: reconstruct a legacy Ruleset from a program."""
    errors = validate_program(program)
    if errors:
        raise ValueError("invalid rule program: " + "; ".join(errors))
    p = canonical_program(program)
    board = p["board"]
    setup = p["setup"]
    specs = [player_rules_from_dict(s) for s in p.get("players", [])]
    if len(specs) != 2:
        raise ValueError("program must have two player specs")
    width, height = int(board["width"]), int(board["height"])
    base_kwargs: dict[str, Any] = {
        "width": width,
        "height": height,
        "blocked": tuple(int(c) for c in board.get("blocked", [])),
        "mode": str(setup["mode"]),
        "pie_rule": bool(setup.get("pie_rule", False)),
        "initial": str(setup.get("initial", "none")),
        "max_turns": int(setup["max_turns"]),
        "repetition_limit": setup.get("repetition_limit"),
        "pieces": tuple(piece_def_from_dict(x) for x in setup.get("pieces", [])),
        "initial_pieces": tuple(
            (int(i[0]), int(i[1]), str(i[2])) for i in setup.get("initial_pieces", [])
        ),
        "komi": float(setup.get("komi", 0.0)),
        "ko_rule": str(setup.get("ko_rule", "simple")),
        "allow_suicide": bool(setup.get("allow_suicide", False)),
        "passes_to_end": int(setup.get("passes_to_end", 2)),
        "royal_check": bool(setup.get("royal_check", False)),
        "expr": specs[0].expr if specs[0].win_type == "expr" else None,
    }
    s0, s1 = specs
    symmetric = s0 == s1
    rs = Ruleset(
        **base_kwargs,
        win_type=s0.win_type,
        k=s0.k,
        directions=s0.directions,
        group_diagonal=s0.group_diagonal,
        misere=s0.misere,
        placement=s0.placement,
        movement=s0.movement,
        capture=s0.capture,
        p0_rules=None if symmetric else s0,
        p1_rules=None if symmetric else s1,
    )
    return normalize(rs)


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
    "program_from_ruleset",
    "program_hash",
    "program_json",
    "ruleset_from_program",
    "validate_program",
]
