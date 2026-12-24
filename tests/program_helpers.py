"""Test helpers for building and validating rule programs directly."""

from autogamer.rules.builders import (
    build_program,
    move_pattern,
    piece_def,
    player_spec,
    with_player_specs,
)
from autogamer.rules.program import canonical_program, program_hash
from autogamer.rules.program_modules import program_summary
from autogamer.rules.program_validate import (
    structural_program_errors,
    validate_program_playable,
)


def make_program(*args, **kwargs):
    return build_program(*args, **kwargs)


def normalize(program):
    return canonical_program(program)


def with_player_rules(program, spec0, spec1):
    return with_player_specs(program, spec0, spec1)


def ruleset_to_dict(program):
    return canonical_program(program)


def ruleset_from_dict(data):
    return canonical_program(data)


def ruleset_hash(program):
    return program_hash(program)


def summary(program):
    return program_summary(canonical_program(program))


def structural_errors(program):
    return structural_program_errors(program)


def validate_ruleset(program, playouts=12, seed=0):
    return validate_program_playable(program, playouts=playouts, seed=seed)
