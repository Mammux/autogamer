"""Generic game engine for canonical rule programs."""

from .game import (
    CompiledRules,
    State,
    action_space_size,
    apply_action,
    compile_rules,
    decode_action,
    initial_state,
    legal_actions,
    position_key,
    step,
)

__all__ = [
    "CompiledRules",
    "State",
    "action_space_size",
    "apply_action",
    "compile_rules",
    "decode_action",
    "initial_state",
    "legal_actions",
    "position_key",
    "step",
]
