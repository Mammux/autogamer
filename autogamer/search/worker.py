"""Worker entry point for parallel rule-set evaluation."""

from __future__ import annotations

import time
from typing import Any

from autogamer.eval.evaluate import EvalConfig, evaluate_program
from autogamer.rules import canonical_ruleset, ruleset_from_dict, ruleset_hash
from autogamer.rules.program import (
    canonical_program,
    program_from_ruleset,
    program_hash,
)
from autogamer.rules.program_modules import program_summary


def error_record(
    rs_dict: dict[str, Any] | None,
    cfg_dict: dict[str, Any],
    exc: BaseException,
    program: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        if program is not None:
            prog = canonical_program(program)
        else:
            prog = program_from_ruleset(canonical_ruleset(ruleset_from_dict(rs_dict or {})))
    except Exception:
        prog = None
    p_hash = program_hash(prog) if prog is not None else "error"
    out: dict[str, Any] = {
        "ruleset_hash": p_hash,
        "program_hash": p_hash,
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
        out["summary"] = program_summary(prog)
    return out


def evaluate_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one evaluation (program-first) in a worker process."""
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
        else:
            prog = program_from_ruleset(canonical_ruleset(ruleset_from_dict(rs_dict)))
        cfg = EvalConfig(**cfg_dict)
        rec = evaluate_program(
            prog,
            cfg,
            save_games=(fidelity in ("full", "verified")),
            model_dir=model_dir,
        )
    except Exception as exc:  # keep the run alive if one candidate breaks
        rec = error_record(rs_dict, cfg_dict, exc, program=program)
    rec["duration_s"] = round(time.time() - t0, 2)
    return rec
