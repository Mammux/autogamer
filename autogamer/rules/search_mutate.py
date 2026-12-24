"""Search-facing mutation API over canonical rule programs.

Rule programs are the primary search representation.  Every candidate is
canonicalized through the board-symmetry canonicalizer and verified to round
trip through the legacy ``Ruleset`` compatibility projection, so the engine
can keep its optimized execution paths while search, storage, lineage and
caching use versioned program hashes.

Two mutation paths are mixed:

* legacy structured operators over the projected Ruleset (all existing family,
  mechanic, piece/Go and expression-objective operators), then converted back
  to a canonical program;
* program-native module/parameter operators (e.g. Go trigger parameters and
  piece royal-check legality) that edit the program/engine plan directly and
  re-synchronize the legacy projection.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from .complexity import rule_complexity
from .mutate import propose_mutation_named
from .schema import KO_RULES, normalize
from .validate import structural_errors
from .program import (
    canonical_program,
    program_from_ruleset,
    program_hash,
    ruleset_from_program,
    validate_program,
)
from .canonical import canonical_ruleset


def program_to_ruleset(program: dict[str, Any]) -> Any:
    p = canonical_program(program)
    return ruleset_from_program(p)


def canonicalize_program_for_search(program: dict[str, Any]) -> dict[str, Any]:
    """Canonical program under board symmetries, verified round-trip safe."""
    p = canonical_program(program)
    rs = ruleset_from_program(p)
    rs_c = canonical_ruleset(rs)
    return canonical_program(program_from_ruleset(rs_c))


def program_roundtrips(program: dict[str, Any]) -> bool:
    """True if the engine-compatible Ruleset projection exactly reproduces the program."""
    try:
        p = canonical_program(program)
        if validate_program(p):
            return False
        rs = ruleset_from_program(p)
        if structural_errors(rs):
            return False
        p2 = canonical_program(program_from_ruleset(rs))
        return p == p2
    except Exception:
        return False


def program_family(program: dict[str, Any]) -> str:
    p = canonical_program(program)
    setup = p.get("setup", {})
    mode = setup.get("mode", "place")
    if mode == "go":
        return "go"
    if mode == "pieces" or setup.get("pieces"):
        return "pieces"
    return "classic"


def program_summary(program: dict[str, Any]) -> str:
    from .schema import summary

    return summary(ruleset_from_program(canonical_program(program)))


def program_from_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical program from an evaluation record (legacy fallback)."""
    if record.get("program") is not None:
        return canonical_program(record["program"])
    from .schema import ruleset_from_dict

    rs = ruleset_from_dict(record["ruleset"])
    return canonical_program(program_from_ruleset(canonical_ruleset(rs)))


def record_program_hash(record: dict[str, Any]) -> str:
    if record.get("program_hash"):
        return str(record["program_hash"])
    return program_hash(program_from_record(record))


def _program_check_toggle(
    program: dict[str, Any], rng: np.random.Generator
) -> tuple[dict[str, Any], list[str]] | None:
    p = canonical_program(program)
    rs = ruleset_from_program(p)
    if rs.mode != "pieces" or not any(piece.royal for piece in rs.pieces):
        return None
    new_val = not rs.royal_check
    rs2 = normalize(replace(rs, royal_check=new_val))
    if structural_errors(rs2):
        return None
    try:
        cand = canonical_program(program_from_ruleset(canonical_ruleset(rs2)))
    except Exception:
        return None
    if not program_roundtrips(cand):
        return None
    return cand, ["program_check"]


def _program_trigger_params(
    program: dict[str, Any], rng: np.random.Generator
) -> tuple[dict[str, Any], list[str]] | None:
    p = canonical_program(program)
    rs = ruleset_from_program(p)
    if rs.mode != "go":
        return None
    options = ["passes", "ko", "suicide"]
    kind = options[int(rng.integers(len(options)))]
    if kind == "passes":
        choices = [v for v in (1, 2, 3, 4) if v != rs.passes_to_end]
        rs2 = normalize(replace(rs, passes_to_end=int(choices[int(rng.integers(len(choices)))])))
    elif kind == "ko":
        choices = [v for v in KO_RULES if v != rs.ko_rule]
        rs2 = normalize(replace(rs, ko_rule=choices[int(rng.integers(len(choices)))]))
    else:
        rs2 = normalize(replace(rs, allow_suicide=not rs.allow_suicide))
    if structural_errors(rs2):
        return None
    try:
        cand = canonical_program(program_from_ruleset(canonical_ruleset(rs2)))
    except Exception:
        return None
    if not program_roundtrips(cand):
        return None
    return cand, ["program_trigger"]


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
    rs0 = ruleset_from_program(p0)
    can_check = rs0.mode == "pieces" and any(piece.royal for piece in rs0.pieces)
    can_go = rs0.mode == "go"
    # Weighted mix of the legacy structured operator suite and program-native
    # module/parameter operators.  Adaptive weights apply to the program-native
    # names as well as to the names returned by legacy operators.
    names = ["legacy"]
    weights = [1.0 * max(0.1, float((operator_weights or {}).get("legacy", 1.0)))]
    if can_check:
        names.append("program_check")
        weights.append(0.22 * max(0.1, float((operator_weights or {}).get("program_check", 1.0))))
    if can_go:
        names.append("program_trigger")
        weights.append(0.3 * max(0.1, float((operator_weights or {}).get("program_trigger", 1.0))))
    probs = np.asarray(weights, dtype=float)
    probs /= probs.sum()
    for _ in range(max_attempts):
        path = names[int(rng.choice(len(names), p=probs))]
        if path == "legacy":
            res = propose_mutation_named(
                rs0,
                rng,
                operator_weights=operator_weights,
                n_ops=n_ops,
            )
            if res is None:
                continue
            cand_rs, ops = res
            try:
                cand_c = canonical_ruleset(cand_rs)
                cand_p = canonical_program(program_from_ruleset(cand_c))
            except Exception:
                continue
            if not program_roundtrips(cand_p):
                continue
            if max_complexity_score is not None and max_complexity_score >= 0:
                if rule_complexity(cand_c)["score"] > max_complexity_score:
                    continue
            if program_hash(cand_p) == h0:
                continue
            return cand_p, list(ops)
        if path == "program_check":
            res = _program_check_toggle(p0, rng)
        else:
            res = _program_trigger_params(p0, rng)
        if res is None:
            continue
        cand_p, ops = res
        if program_hash(cand_p) == h0:
            continue
        if max_complexity_score is not None and max_complexity_score >= 0:
            try:
                if rule_complexity(ruleset_from_program(cand_p))["score"] > max_complexity_score:
                    continue
            except Exception:
                continue
        return cand_p, ops
    return None


__all__ = [
    "canonicalize_program_for_search",
    "program_family",
    "program_from_record",
    "program_roundtrips",
    "program_summary",
    "program_to_ruleset",
    "propose_program_mutation",
    "record_program_hash",
]
