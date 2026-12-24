"""Worker entry point for parallel rule-set evaluation."""

from __future__ import annotations

import time
from typing import Any

from autogamer.eval.evaluate import EvalConfig, evaluate_ruleset
from autogamer.rules import ruleset_from_dict, ruleset_hash, ruleset_to_dict
from autogamer.rules.program import (
    canonical_program,
    program_from_ruleset,
    program_hash,
    ruleset_from_program,
)
from autogamer.rules.schema import summary


def error_record(
    rs_dict: dict[str, Any] | None,
    cfg_dict: dict[str, Any],
    exc: BaseException,
    program: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rs = ruleset_from_dict(rs_dict or {})
    try:
        prog = canonical_program(program) if program is not None else program_from_ruleset(rs)
    except Exception:
        prog = None
    p_hash = program_hash(prog) if prog is not None else ruleset_hash(rs)
    legacy_hash = ruleset_hash(rs)
    out: dict[str, Any] = {
        "ruleset_hash": p_hash,
        "program_hash": p_hash,
        "legacy_ruleset_hash": legacy_hash,
        "ruleset": ruleset_to_dict(rs),
        "summary": summary(rs),
        "valid": False,
        "errors": [f"evaluation error: {type(exc).__name__}: {exc}"],
        "fidelity": cfg_dict.get("fidelity", "full"),
        "score": 0.0,
        "interesting": False,
        "criteria": {},
        "descriptors": {},
        "training": {},
        "sample_games": [],
        "config": cfg_dict,
    }
    if prog is not None:
        out["program"] = prog
    return out


def evaluate_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one evaluation in a worker process and return its record."""
    import torch

    torch.set_num_threads(1)
    rs_dict = payload.get("ruleset")
    program = payload.get("program")
    cfg_dict = payload["config"]
    model_dir = payload.get("model_dir")
    fidelity = cfg_dict.get("fidelity", "full")
    t0 = time.time()
    try:
        if program is not None:
            prog = canonical_program(program)
            rs = ruleset_from_program(prog)
            rs_dict = ruleset_to_dict(rs)
        else:
            rs = ruleset_from_dict(rs_dict)
            prog = None
        cfg = EvalConfig(**cfg_dict)
        rec = evaluate_ruleset(
            rs,
            cfg,
            save_games=(fidelity in ("full", "verified")),
            model_dir=model_dir,
            program=prog,
        )
    except Exception as exc:  # keep the run alive if one candidate breaks
        rec = error_record(rs_dict, cfg_dict, exc, program=program)
    rec["duration_s"] = round(time.time() - t0, 2)
    return rec
