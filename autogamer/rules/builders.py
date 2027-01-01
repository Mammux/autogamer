"""Convenient program-native authoring builders.

These construct canonical rule-program dicts directly (no legacy Ruleset
objects or converters) and derive the executable modules via
``sync_program_modules``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .program import canonical_program
from .program_modules import sync_program_modules

DIRECTIONS = ("h", "v", "d1", "d2")
ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
KING = ORTHO + DIAG
KNIGHT = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)


def move_pattern(
    steps: tuple[tuple[int, int], ...] | list[Any] = (),
    rays: tuple[tuple[int, int], ...] | list[Any] = (),
    max_range: int | None = None,
    capture: str = "any",
    relative: bool = False,
    displacement: str = "none",
) -> dict[str, Any]:
    norm_steps = sorted({(int(s[0]), int(s[1])) for s in steps})
    norm_rays = sorted({(int(r[0]), int(r[1])) for r in rays})
    out = {
        "steps": [[a, b] for a, b in norm_steps],
        "rays": [[a, b] for a, b in norm_rays],
        "max_range": int(max_range) if max_range is not None else None,
        "capture": str(capture),
        "relative": bool(relative),
    }
    if displacement not in (None, "", "none"):
        out["displacement"] = str(displacement)
    return out


def piece_def(
    id: str,
    moves: tuple[Any, ...] | list[Any] = (),
    royal: bool = False,
    promotes_to: str | None = None,
    promotion_cells: tuple[Any, ...] | list[Any] | None = None,
    cooldown: int | None = None,
    max_uses: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": str(id),
        "moves": list(moves),
        "royal": bool(royal),
    }
    if promotes_to is not None:
        out["promotes_to"] = str(promotes_to)
    if promotion_cells is not None:
        out["promotion_cells"] = [
            sorted({int(c) for c in group})
            for group in list(promotion_cells)[:2]
        ]
    if cooldown is not None and int(cooldown) > 0:
        out["cooldown"] = int(cooldown)
    if max_uses is not None and int(max_uses) > 0:
        out["max_uses"] = int(max_uses)
    return out


def player_spec(
    win_type: str = "line",
    k: int = 3,
    directions: tuple[str, ...] | list[str] = DIRECTIONS,
    group_diagonal: bool = False,
    misere: bool = False,
    placement: str | None = "any",
    movement: str | None = None,
    capture: str | None = None,
    expr: dict[str, Any] | None = None,
    goal_cells: tuple[int, ...] | list[int] = (),
    goal_mode: str = "all",
    connect_from: tuple[int, ...] | list[int] | None = None,
    connect_to: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    dirs = list(directions)
    if win_type == "line":
        dirs = sorted(set(dirs))
    elif win_type in ("group",):
        dirs = []
    else:
        dirs = []
    if win_type in ("majority", "connect", "expr", "area", "royal", "territory"):
        k = 0
        directions_out = []
        group_diagonal = False
        if win_type in ("connect", "area", "royal"):
            misere = False
    elif win_type == "goal":
        directions_out = []
        group_diagonal = False
        if goal_mode != "at_least":
            k = 0
    else:
        directions_out = dirs
    out: dict[str, Any] = {
        "win_type": str(win_type),
        "k": int(k),
        "directions": directions_out,
        "group_diagonal": bool(group_diagonal),
        "misere": bool(misere),
        "placement": placement,
        "movement": movement,
        "capture": capture,
    }
    if expr is not None:
        out["expr"] = expr
    if win_type == "goal":
        out["goal_cells"] = sorted({int(c) for c in goal_cells})
        out["goal_mode"] = str(goal_mode)
    if connect_from is not None:
        out["connect_from"] = sorted({int(c) for c in connect_from})
    if connect_to is not None:
        out["connect_to"] = sorted({int(c) for c in connect_to})
    return out


def build_program(
    *,
    width: int = 3,
    height: int = 3,
    blocked: tuple[int, ...] | list[int] = (),
    topology: str = "square",
    edges: tuple[Any, ...] | list[Any] = (),
    connect_from: tuple[int, ...] | list[int] | None = None,
    connect_to: tuple[int, ...] | list[int] | None = None,
    win_type: str = "line",
    k: int = 3,
    directions: tuple[str, ...] | list[str] = DIRECTIONS,
    group_diagonal: bool = False,
    misere: bool = False,
    placement: str | None = "any",
    movement: str | None = None,
    capture: str | None = None,
    mode: str = "place",
    pie_rule: bool = False,
    initial: str = "none",
    max_turns: int | None = None,
    p0_rules: dict[str, Any] | None = None,
    p1_rules: dict[str, Any] | None = None,
    pieces: tuple[Any, ...] | list[Any] = (),
    initial_pieces: tuple[Any, ...] | list[Any] = (),
    repetition_limit: Any = "default",
    komi: float = 0.0,
    ko_rule: str = "simple",
    allow_suicide: bool = False,
    passes_to_end: int = 2,
    royal_check: bool = False,
    expr: dict[str, Any] | None = None,
    goal_cells: tuple[int, ...] | list[int] = (),
    goal_mode: str = "all",
    regions: tuple[Any, ...] | list[Any] = (),
    action_points: int = 1,
    phases: list[dict[str, Any]] | None = None,
    phase_objectives: list[dict[str, Any]] | None = None,
    reserve: dict[str, Any] | None = None,
    chain_capture: bool = False,
) -> dict[str, Any]:
    shared = player_spec(
        win_type=win_type,
        k=k,
        directions=directions,
        group_diagonal=group_diagonal,
        misere=misere,
        placement=placement,
        movement=movement,
        capture=capture,
        expr=expr,
        goal_cells=goal_cells,
        goal_mode=goal_mode,
        connect_from=connect_from,
        connect_to=connect_to,
    )
    specs = [dict(shared), dict(shared)]
    if p0_rules is not None:
        specs[0] = dict(p0_rules)
    if p1_rules is not None:
        specs[1] = dict(p1_rules)
    if mode == "place":
        for spec in specs:
            spec["movement"] = None
            spec["placement"] = spec.get("placement") if spec.get("placement") is not None else "any"
    elif mode == "move":
        for spec in specs:
            spec["placement"] = None
            spec["movement"] = spec.get("movement") if spec.get("movement") is not None else "step"
    if mode == "place":
        initial = "none"
    if initial != "none":
        pie_rule = False
    n = int(width) * int(height)
    if repetition_limit == "default":
        repetition_limit = None if mode in ("go", "pieces") else 3
    piece_dicts = []
    for piece in pieces:
        if isinstance(piece, dict):
            piece_dicts.append(piece)
        else:
            piece_dicts.append(
                {
                    "id": str(piece.id),
                    "moves": [
                        move_pattern(
                            steps=m.steps,
                            rays=m.rays,
                            max_range=m.max_range,
                            capture=m.capture,
                            relative=m.relative,
                        )
                        for m in piece.moves
                    ],
                    "royal": bool(piece.royal),
                }
            )
    setup: dict[str, Any] = {
        "mode": str(mode),
        "initial": str(initial),
        "pie_rule": bool(pie_rule),
        "max_turns": int(max_turns if max_turns is not None else 2 * n),
        "repetition_limit": repetition_limit,
        "pieces": sorted(piece_dicts, key=lambda p: str(p.get("id", ""))),
        "initial_pieces": sorted(
            [[int(i[0]), int(i[1]), str(i[2])] for i in initial_pieces]
        ),
        "komi": float(komi),
        "ko_rule": str(ko_rule),
        "allow_suicide": bool(allow_suicide),
        "passes_to_end": int(passes_to_end),
        "royal_check": bool(royal_check),
    }
    if regions:
        setup["regions"] = sorted(
            sorted({int(c) for c in region}) for region in regions
        )
    if int(action_points) > 1:
        setup["action_points"] = int(action_points)
    if reserve is not None:
        setup["reserve"] = deepcopy(reserve)
    if chain_capture:
        setup["chain_capture"] = True
    if phases is not None:
        setup["phases"] = deepcopy(phases)
    if phase_objectives is not None:
        for spec in specs:
            spec["phase_objectives"] = deepcopy(phase_objectives)
    board: dict[str, Any] = {
        "width": int(width),
        "height": int(height),
        "blocked": sorted(int(c) for c in blocked),
    }
    if str(topology) != "square":
        board["topology"] = str(topology)
    if edges:
        board["edges"] = sorted(
            [[min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))] for e in edges]
        )
    base = {
        "schema": "autogamer.rule-ir",
        "version": 2,
        "board": board,
        "setup": setup,
        "players": specs,
    }
    return canonical_program(sync_program_modules(base))


def with_player_specs(
    program: dict[str, Any], p0_rules: dict[str, Any], p1_rules: dict[str, Any]
) -> dict[str, Any]:
    base = {
        "schema": "autogamer.rule-ir",
        "version": 2,
        "board": dict(program.get("board") or {}),
        "setup": dict(program.get("setup") or {}),
        "players": [dict(p0_rules), dict(p1_rules)],
    }
    return canonical_program(sync_program_modules(base))


__all__ = [
    "DIAG",
    "DIRECTIONS",
    "KING",
    "KNIGHT",
    "ORTHO",
    "build_program",
    "move_pattern",
    "piece_def",
    "player_spec",
    "with_player_specs",
]
