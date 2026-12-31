"""Shared constants for the rule-program language and engine."""

from __future__ import annotations

DIRECTIONS = ("h", "v", "d1", "d2")
WIN_TYPES = ("line", "group", "majority", "royal", "area", "connect", "expr", "goal", "territory")
KO_RULES = ("simple", "superko", "none")
PLACEMENTS = ("any", "adjacent_own", "adjacent_stones", "gravity")
MOVEMENTS = ("step", "king", "slide", "queen", "any")
CAPTURES = ("replacement", "custodian", "flip")
MODES = ("place", "move", "both", "place_then_move", "tempo", "pieces", "go")
INITIALS = ("none", "corners", "checker")
PATTERN_CAPTURES = ("any", "empty", "capture")

MIN_SIZE = 3
MAX_SIZE = 8
MAX_CELLS = 64
MAX_CLASSIC_SIZE = 6
