"""Hand-written rulesets used as calibration anchors and search seeds."""

from __future__ import annotations

from .schema import (
    DIRECTIONS,
    MovePattern,
    PieceDef,
    PlayerRules,
    Ruleset,
    normalize,
    with_player_rules,
)

_ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_KING = _ORTHO + _DIAG
_KNIGHT = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)


def _simple_chess() -> Ruleset:
    """8x8 chess-like variant: no castling, en passant, promotion or check rules.

    Kings are ordinary capturable royal pieces (capturing one wins immediately),
    pawns move one square forward and capture diagonally, a player with no legal
    moves loses, and the only draw is reaching max_turns.
    """
    pieces = (
        PieceDef(id="K", moves=(MovePattern(steps=_KING),), royal=True),
        PieceDef(id="Q", moves=(MovePattern(rays=_KING),)),
        PieceDef(id="R", moves=(MovePattern(rays=_ORTHO),)),
        PieceDef(id="B", moves=(MovePattern(rays=_DIAG),)),
        PieceDef(id="N", moves=(MovePattern(steps=_KNIGHT),)),
        PieceDef(
            id="P",
            moves=(
                MovePattern(steps=((0, -1),), capture="empty", relative=True),
                MovePattern(steps=((-1, -1), (1, -1)), capture="capture", relative=True),
            ),
        ),
    )
    back = ("R", "N", "B", "Q", "K", "B", "N", "R")
    initial: list[tuple[int, int, str]] = []
    for x, pid in enumerate(back):
        initial.append((1, 0 * 8 + x, pid))  # black (O) back rank, top
        initial.append((1, 1 * 8 + x, "P"))
        initial.append((0, 6 * 8 + x, "P"))  # white (X) pawns
        initial.append((0, 7 * 8 + x, pid))  # white back rank, bottom
    return normalize(
        Ruleset(
            width=8,
            height=8,
            mode="pieces",
            win_type="royal",
            pieces=pieces,
            initial_pieces=tuple(initial),
            max_turns=200,
            repetition_limit=None,
        )
    )


def _mini_go_7x7() -> Ruleset:
    """7x7 mini-Go: area scoring, komi 0.5, simple ko, suicide forbidden, two passes end."""
    return normalize(
        Ruleset(
            width=7,
            height=7,
            mode="go",
            win_type="area",
            komi=0.5,
            ko_rule="simple",
            allow_suicide=False,
            passes_to_end=2,
            max_turns=240,
            repetition_limit=None,
        )
    )

BUILTINS: dict[str, Ruleset] = {
    "tic_tac_toe": normalize(
        Ruleset(width=3, height=3, win_type="line", k=3, directions=DIRECTIONS, mode="place", max_turns=18)
    ),
    "misere_tic_tac_toe": normalize(
        Ruleset(
            width=3,
            height=3,
            win_type="line",
            k=3,
            directions=DIRECTIONS,
            misere=True,
            mode="place",
            max_turns=18,
        )
    ),
    "three_in_row_4x4": normalize(
        Ruleset(width=4, height=4, win_type="line", k=3, directions=DIRECTIONS, mode="place", max_turns=32)
    ),
    "four_in_row_5x5": normalize(
        Ruleset(width=5, height=5, win_type="line", k=4, directions=DIRECTIONS, mode="place", max_turns=50)
    ),
    "five_in_row_6x6": normalize(
        Ruleset(width=6, height=6, win_type="line", k=5, directions=DIRECTIONS, mode="place", max_turns=72)
    ),
    "custodian_4x4": normalize(
        Ruleset(
            width=4,
            height=4,
            win_type="line",
            k=3,
            directions=DIRECTIONS,
            mode="place",
            capture="custodian",
            max_turns=32,
        )
    ),
    "flip_4x4": normalize(
        Ruleset(
            width=4,
            height=4,
            win_type="line",
            k=3,
            directions=DIRECTIONS,
            mode="place",
            capture="flip",
            max_turns=32,
        )
    ),
    "place_or_move_4x4": normalize(
        Ruleset(
            width=4,
            height=4,
            win_type="line",
            k=3,
            directions=DIRECTIONS,
            mode="both",
            placement="any",
            movement="step",
            capture="custodian",
            max_turns=64,
        )
    ),
    "race_5x5": normalize(
        Ruleset(
            width=5,
            height=5,
            win_type="line",
            k=4,
            directions=("h", "v"),
            mode="place_then_move",
            placement="any",
            movement="king",
            max_turns=100,
        )
    ),
    "checker_war_4x4": normalize(
        Ruleset(
            width=4,
            height=4,
            win_type="line",
            k=4,
            directions=("h", "v"),
            mode="move",
            movement="step",
            capture="replacement",
            initial="checker",
            max_turns=64,
        )
    ),
    "unequal_lines_5x5": with_player_rules(
        Ruleset(width=5, height=5, mode="place", max_turns=50),
        PlayerRules(k=4, directions=DIRECTIONS, placement="any"),
        PlayerRules(k=5, directions=DIRECTIONS, placement="any"),
    ),
    "directional_lines_5x5": with_player_rules(
        Ruleset(width=5, height=5, mode="place", max_turns=50),
        PlayerRules(k=4, directions=("h",), placement="any"),
        PlayerRules(k=4, directions=("v",), placement="any"),
    ),
    "connect_5x5": normalize(
        Ruleset(
            width=5,
            height=5,
            win_type="connect",
            mode="place",
            placement="any",
            max_turns=50,
        )
    ),
    "simple_chess": _simple_chess(),
    "mini_go_7x7": _mini_go_7x7(),
}


def get_builtin(name: str) -> Ruleset:
    if name not in BUILTINS:
        raise KeyError(f"unknown builtin {name!r}; choose from {sorted(BUILTINS)}")
    return BUILTINS[name]
