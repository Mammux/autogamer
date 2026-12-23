"""Hand-written rulesets used as calibration anchors and search seeds."""

from __future__ import annotations

from .schema import DIRECTIONS, PlayerRules, Ruleset, normalize, with_player_rules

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
}


def get_builtin(name: str) -> Ruleset:
    if name not in BUILTINS:
        raise KeyError(f"unknown builtin {name!r}; choose from {sorted(BUILTINS)}")
    return BUILTINS[name]
