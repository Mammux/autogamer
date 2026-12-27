"""Search-facing mutation API over canonical rule programs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .complexity import program_complexity
from .program import canonical_program, program_hash
from .program_canonical import canonicalize_program as canonicalize_program_for_search
from .program_modules import program_summary
from .program_mutate import mutate_program
from .program_ops import (
    propose_program_base_mutation,
    propose_program_crossover,
    propose_program_module_crossover,
)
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


def program_quick_viable(program: dict[str, Any]) -> bool:
    """Cheap pre-evaluation filter matching the deterministic validation gates.

    Rejects programs whose initial position is already terminal, has no legal
    actions, or lets the first player win immediately, without sampling random
    playouts.  Full validation still runs in the evaluation worker.
    """
    try:
        from autogamer.engine.game import (
            ONGOING,
            compile_rules,
            initial_state,
            legal_actions,
            step,
        )

        compiled = compile_rules(program)
        st = initial_state(compiled)
        if st.result != ONGOING:
            return False
        actions = legal_actions(compiled, st)
        if not actions:
            return False
        for a in actions:
            if step(compiled, st, a).result == 0:
                return False
        return True
    except Exception:
        return False


def program_from_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical program from an evaluation record."""
    if record.get("program") is None:
        raise ValueError("evaluation record has no rule program; migrate the run first")
    return canonical_program(record["program"])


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
    module_mutation_prob: float = 0.15,
) -> tuple[dict[str, Any], list[str]] | None:
    """Mutate a canonical rule program, returning (new_program, operator_names)."""
    p0 = canonicalize_program_for_search(program)
    h0 = program_hash(p0)
    for _ in range(max_attempts):
        if rng.random() < float(module_mutation_prob):
            cand = mutate_program(p0, rng)
            cand = canonical_program(cand)
            if program_hash(cand) == h0:
                continue
            if max_complexity_score is not None and max_complexity_score >= 0:
                if program_complexity(cand)["score"] > max_complexity_score:
                    continue
            if structural_program_errors(cand):
                continue
            if not program_quick_viable(cand):
                continue
            return cand, ["module"]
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
        if not program_quick_viable(cand):
            continue
        return cand, list(ops)
    return None


def propose_program_recombination(
    parent_a: dict[str, Any],
    parent_b: dict[str, Any],
    rng: np.random.Generator,
    max_complexity_score: int | None = 12,
) -> dict[str, Any] | None:
    a = canonicalize_program_for_search(parent_a)
    b = canonicalize_program_for_search(parent_b)
    cand = propose_program_crossover(
        a, b, rng, max_complexity_score=max_complexity_score
    )
    if cand is None:
        return None
    cand = canonicalize_program_for_search(cand)
    if program_hash(cand) in (program_hash(a), program_hash(b)):
        return None
    if structural_program_errors(cand):
        return None
    if not program_quick_viable(cand):
        return None
    return cand


def propose_program_module_recombination(
    parent_a: dict[str, Any],
    parent_b: dict[str, Any],
    rng: np.random.Generator,
    max_complexity_score: int | None = 12,
) -> dict[str, Any] | None:
    a = canonicalize_program_for_search(parent_a)
    b = canonicalize_program_for_search(parent_b)
    cand = propose_program_module_crossover(
        a, b, rng, max_complexity_score=max_complexity_score
    )
    if cand is None:
        return None
    cand = canonicalize_program_for_search(cand)
    if program_hash(cand) in (program_hash(a), program_hash(b)):
        return None
    if structural_program_errors(cand):
        return None
    if not program_quick_viable(cand):
        return None
    return cand


__all__ = [
    "canonicalize_program_for_search",
    "program_family",
    "program_from_record",
    "program_is_valid",
    "program_quick_viable",
    "program_summary",
    "propose_program_mutation",
    "propose_program_module_recombination",
    "propose_program_recombination",
    "record_program_hash",
]
