"""Hand-written program-native builtin rule programs used as calibration anchors and search seeds."""

from __future__ import annotations

from typing import Any

from .builders import (
    DIAG,
    DIRECTIONS,
    KING,
    KNIGHT,
    ORTHO,
    build_program,
    move_pattern,
    piece_def,
    player_spec,
)


def _simple_chess() -> dict[str, Any]:
    pieces = [
        piece_def("K", [move_pattern(steps=KING)], royal=True),
        piece_def("Q", [move_pattern(rays=KING)]),
        piece_def("R", [move_pattern(rays=ORTHO)]),
        piece_def("B", [move_pattern(rays=DIAG)]),
        piece_def("N", [move_pattern(steps=KNIGHT)]),
        piece_def(
            "P",
            [
                move_pattern(steps=((-1, -1), (1, -1)), capture="capture", relative=True),
                move_pattern(steps=((0, -1),), capture="empty", relative=True),
            ],
        ),
    ]
    back = ("R", "N", "B", "Q", "K", "B", "N", "R")
    initial: list[list[Any]] = []
    for x, pid in enumerate(back):
        initial.append([1, 0 * 8 + x, pid])
        initial.append([1, 1 * 8 + x, "P"])
        initial.append([0, 6 * 8 + x, "P"])
        initial.append([0, 7 * 8 + x, pid])
    return build_program(
        width=8,
        height=8,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        pieces=pieces,
        initial_pieces=initial,
        max_turns=200,
        repetition_limit=None,
    )


def _mini_go_7x7() -> dict[str, Any]:
    return build_program(
        width=7,
        height=7,
        mode="go",
        win_type="area",
        placement=None,
        movement=None,
        capture=None,
        komi=0.5,
        ko_rule="simple",
        allow_suicide=False,
        passes_to_end=2,
        max_turns=240,
        repetition_limit=None,
    )


def _classic(
    width: int,
    height: int,
    *,
    win_type: str = "line",
    k: int = 3,
    directions: tuple[str, ...] = DIRECTIONS,
    capture: str | None = None,
    mode: str = "place",
    placement: str | None = "any",
    movement: str | None = None,
    initial: str = "none",
    misere: bool = False,
    max_turns: int | None = None,
    p0_rules: dict[str, Any] | None = None,
    p1_rules: dict[str, Any] | None = None,
    topology: str = "square",
    edges: tuple[Any, ...] | list[Any] = (),
    connect_from: tuple[int, ...] | list[int] | None = None,
    connect_to: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    return build_program(
        width=width,
        height=height,
        topology=topology,
        edges=edges,
        win_type=win_type,
        k=k,
        directions=directions,
        capture=capture,
        mode=mode,
        placement=placement,
        movement=movement,
        initial=initial,
        misere=misere,
        max_turns=max_turns,
        p0_rules=p0_rules,
        p1_rules=p1_rules,
        connect_from=connect_from,
        connect_to=connect_to,
    )


def _hex_chess_4x4() -> dict[str, Any]:
    hex_dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    pieces = [
        piece_def("K", (move_pattern(steps=hex_dirs),), royal=True),
        piece_def("R", (move_pattern(rays=hex_dirs),)),
    ]
    return build_program(
        width=4,
        height=4,
        topology="hex",
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        pieces=pieces,
        initial_pieces=((0, 0, "K"), (0, 5, "R"), (1, 15, "K"), (1, 10, "R")),
        max_turns=64,
        repetition_limit=None,
    )


def _graph_connect_3x3() -> dict[str, Any]:
    edges = [
        (0, 1), (1, 2), (0, 3), (3, 6), (6, 7), (7, 8), (2, 5), (5, 8),
        (1, 4), (4, 7), (3, 4), (4, 5),
    ]
    return build_program(
        width=3,
        height=3,
        topology="graph",
        edges=edges,
        win_type="connect",
        placement="any",
        movement=None,
        capture=None,
        max_turns=18,
        p0_rules=player_spec(
            win_type="connect", placement="any",
            connect_from=(0, 1, 2), connect_to=(6, 7, 8),
        ),
        p1_rules=player_spec(
            win_type="connect", placement="any",
            connect_from=(0, 3, 6), connect_to=(2, 5, 8),
        ),
    )


def _graph_race_3x3() -> dict[str, Any]:
    edges = [
        (0, 1), (1, 2), (0, 3), (3, 6), (6, 7), (7, 8), (2, 5), (5, 8),
        (1, 4), (4, 7), (3, 4), (4, 5),
    ]
    return build_program(
        width=3,
        height=3,
        topology="graph",
        edges=edges,
        win_type="line",
        k=3,
        directions=(),
        mode="both",
        placement="any",
        movement="step",
        capture="replacement",
        initial="corners",
        max_turns=32,
    )


def _graph_lines_4x4() -> dict[str, Any]:
    edges = []
    for y in range(4):
        for x in range(4):
            c = y * 4 + x
            if x + 1 < 4:
                edges.append((c, c + 1))
            if y + 1 < 4:
                edges.append((c, c + 4))
    return build_program(
        width=4,
        height=4,
        topology="graph",
        edges=edges,
        win_type="line",
        k=4,
        directions=(),
        mode="both",
        placement="any",
        movement="king",
        capture="replacement",
        initial="corners",
        max_turns=64,
    )


def _piece_drop_4x4() -> dict[str, Any]:
    pieces = [
        piece_def("K", [move_pattern(steps=KING)], royal=True),
        piece_def("P", [move_pattern(steps=ORTHO)]),
    ]
    initial = [(0, 0, "K"), (0, 1, "P"), (1, 15, "K"), (1, 14, "P")]
    return build_program(
        width=4,
        height=4,
        mode="pieces",
        win_type="royal",
        placement=None,
        movement=None,
        capture=None,
        pieces=pieces,
        initial_pieces=initial,
        reserve={"initial": [2, 2], "capture_to_reserve": True, "piece": "P"},
        max_turns=64,
        repetition_limit=None,
    )


def _go_lines_5x5() -> dict[str, Any]:
    return build_program(
        width=5,
        height=5,
        mode="go",
        win_type="line",
        k=3,
        directions=("h", "v"),
        placement=None,
        movement=None,
        capture=None,
        komi=0.5,
        ko_rule="simple",
        allow_suicide=False,
        passes_to_end=2,
        max_turns=100,
        repetition_limit=None,
    )


BUILTINS: dict[str, dict[str, Any]] = {
    "tic_tac_toe": _classic(3, 3, k=3, max_turns=18),
    "misere_tic_tac_toe": _classic(3, 3, k=3, misere=True, max_turns=18),
    "three_in_row_4x4": _classic(4, 4, k=3, max_turns=32),
    "four_in_row_5x5": _classic(5, 5, k=4, max_turns=50),
    "five_in_row_6x6": _classic(6, 6, k=5, max_turns=72),
    "custodian_4x4": _classic(4, 4, k=3, capture="custodian", max_turns=32),
    "flip_4x4": _classic(4, 4, k=3, capture="flip", max_turns=32),
    "place_or_move_4x4": _classic(
        4,
        4,
        k=3,
        mode="both",
        placement="any",
        movement="step",
        capture="custodian",
        max_turns=64,
    ),
    "race_5x5": _classic(
        5,
        5,
        k=4,
        directions=("h", "v"),
        mode="place_then_move",
        placement="any",
        movement="king",
        max_turns=100,
    ),
    "checker_war_4x4": _classic(
        4,
        4,
        k=4,
        directions=("h", "v"),
        mode="move",
        placement=None,
        movement="step",
        capture="replacement",
        initial="checker",
        max_turns=64,
    ),
    "unequal_lines_5x5": _classic(
        5,
        5,
        k=4,
        max_turns=50,
        p0_rules=player_spec(k=4, directions=DIRECTIONS, placement="any"),
        p1_rules=player_spec(k=5, directions=DIRECTIONS, placement="any"),
    ),
    "directional_lines_5x5": _classic(
        5,
        5,
        k=4,
        max_turns=50,
        p0_rules=player_spec(k=4, directions=("h",), placement="any"),
        p1_rules=player_spec(k=4, directions=("v",), placement="any"),
    ),
    "connect_5x5": _classic(
        5,
        5,
        win_type="connect",
        placement="any",
        max_turns=50,
    ),
    "tempo_4x4": _classic(
        4,
        4,
        k=3,
        mode="tempo",
        placement="any",
        movement="step",
        capture="flip",
        max_turns=64,
    ),
    "chain_capture_4x4": build_program(
        width=4,
        height=4,
        win_type="line",
        k=4,
        directions=("h", "v"),
        mode="move",
        placement=None,
        movement="king",
        capture="replacement",
        initial="checker",
        max_turns=64,
        chain_capture=True,
    ),
    "drop_duel_4x4": build_program(
        width=4,
        height=4,
        win_type="line",
        k=3,
        directions=DIRECTIONS,
        mode="both",
        placement=None,
        movement="step",
        capture="replacement",
        initial="corners",
        max_turns=64,
        reserve={"initial": [2, 2], "capture_to_reserve": True},
    ),
    "hex_lines_4x4": _classic(
        4,
        4,
        topology="hex",
        k=3,
        directions=("h", "d1", "d2"),
        max_turns=32,
    ),
    "hex_connect_5x5": _classic(
        5,
        5,
        topology="hex",
        win_type="connect",
        placement="any",
        max_turns=50,
    ),
    "hex_chess_4x4": _hex_chess_4x4(),
    "graph_connect_3x3": _graph_connect_3x3(),
    "graph_race_3x3": _graph_race_3x3(),
    "simple_chess": _simple_chess(),
    "mini_go_7x7": _mini_go_7x7(),
    "graph_lines_4x4": _graph_lines_4x4(),
    "piece_drop_4x4": _piece_drop_4x4(),
    "go_lines_5x5": _go_lines_5x5(),
}


def get_builtin(name: str) -> dict[str, Any]:
    if name not in BUILTINS:
        raise KeyError(f"unknown builtin {name!r}; choose from {sorted(BUILTINS)}")
    return BUILTINS[name]
