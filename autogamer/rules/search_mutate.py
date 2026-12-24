"""Search-facing mutation API over canonical rule programs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .canonical import canonical_ruleset
from .program import canonical_program, program_from_ruleset, program_hash
from .program_canonical import canonicalize_program as canonicalize_program_for_search
from .program_modules import program_summary
from .program_ops import propose_program_base_mutation
from .program_validate import structural_program_errors


def program_family(program: dict[str, Any]) -> str:
    p = canonical_program(program)
    setup = p.get("setup", {})
    mode = setup.get("mode", "place")
    if mode == "go":
        return "go"
    if mode == "pieces" or setup.get("pieces"):
        return "pieces"
    return "classic"


def program_is_valid(program: dict[str, Any]) -> bool:
    try:
        return not structural_program_errors(program)
    except Exception:
        return False


def program_from_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical program from an evaluation record (legacy fallback for old runs)."""
    if record.get("program") is not None:
        return canonical_program(record["program"])
    from .schema import ruleset_from_dict

    rs = ruleset_from_dict(record["ruleset"])
    return canonical_program(program_from_ruleset(canonical_ruleset(rs)))


def record_program_hash(record: dict[str, Any]) -> str:
    if record.get("program_hash"):
        return str(record["program_hash"])
    return program_hash(program_from_record(record))


def propose_program_mutation(
    program: dict[str, Any],
    rng: np.random.Generator,
    max_attempts: int = 40,
    operator_weights: dict[str, float] | None = None,
    n_ops: int | None = None,
    max_complexity_score: int | None = 12,
) -> tuple[dict[str, Any], list[str]] | None:
    """Mutate a canonical rule program, returning (new_program, operator_names)."""
    p0 = canonicalize_program_for_search(program)
    h0 = program_hash(p0)
    for _ in range(max_attempts):
        res = propose_program_base_mutation(
            p0,
            rng,
            operator_weights=operator_weights,
            n_ops=n_ops,
            max_complexity_score=max_complexity_score,
        )
        if res is None:
            continue
        cand, ops = res
        cand = canonicalize_program_for_search(cand)
        if program_hash(cand) == h0:
            continue
        if structural_program_errors(cand):
            continue
        return cand, list(ops)
    return None


__all__ = [
    "canonicalize_program_for_search",
    "program_family",
    "program_from_record",
    "program_is_valid",
    "program_summary",
    "propose_program_mutation",
    "record_program_hash",
]
