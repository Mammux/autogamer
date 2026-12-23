"""Worker entry point for parallel rule-set evaluation."""

from __future__ import annotations

import time
from typing import Any

from autogamer.eval.evaluate import EvalConfig, evaluate_ruleset
from autogamer.rules import ruleset_from_dict, ruleset_hash, ruleset_to_dict
from autogamer.rules.schema import summary


def error_record(rs_dict: dict[str, Any], cfg_dict: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    rs = ruleset_from_dict(rs_dict)
    return {
        "ruleset_hash": ruleset_hash(rs),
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


def evaluate_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one evaluation in a worker process and return its record."""
    import torch

    torch.set_num_threads(1)
    rs_dict = payload["ruleset"]
    cfg_dict = payload["config"]
    model_dir = payload.get("model_dir")
    fidelity = cfg_dict.get("fidelity", "full")
    rs = ruleset_from_dict(rs_dict)
    cfg = EvalConfig(**cfg_dict)
    t0 = time.time()
    try:
        rec = evaluate_ruleset(
            rs,
            cfg,
            save_games=(fidelity in ("full", "verified")),
            model_dir=model_dir,
        )
    except Exception as exc:  # keep the run alive if one candidate breaks
        rec = error_record(rs_dict, cfg_dict, exc)
    rec["duration_s"] = round(time.time() - t0, 2)
    return rec
