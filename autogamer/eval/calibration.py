"""Evaluation score calibration metadata and profile adjustments.

The weights and thresholds here are versioned so records remain interpretable
after later recalibrations.  Update ``CALIBRATION_VERSION`` whenever the score
semantics or calibrated constants change (and bump the shared cache schema).
"""

from __future__ import annotations

from typing import Any, Mapping

CALIBRATION_VERSION = "2"

# Step-6 calibrated scoring constants: ridge/anchor-constrained fit against the
# 12 held-out full->verified pairs and the 19-builtin calibration benchmark
# (see docs/calibration-step6.md).  Planning weight dropped because the
# previous gravity-flip outlier had the highest planning score but collapsed on
# verification; decisiveness/depth were raised so solved draws stay below the
# top high-ceiling anchors.
DEFAULT_CRITERIA_WEIGHTS: dict[str, float] = {
    "depth": 0.23,
    "skill": 0.15,
    "balance": 0.17,
    "decisiveness": 0.20,
    "tension": 0.11,
    "diversity": 0.14,
}
DEFAULT_PLANNING_WEIGHT = 0.05
DEFAULT_CONFIDENCE_Z = 1.0
DEFAULT_INTERESTING_THRESHOLD = 0.56
DEFAULT_CONFIRM_THRESHOLD = 0.62
DEFAULT_VERIFY_SPECIAL_THRESHOLD = 0.45
DEFAULT_VERIFIED_GOOD_THRESHOLD = 0.55
DEFAULT_FAMILY_RELIABILITY: dict[str, float] = {
    "classic": 1.0,
    # Reduced rows/games profiles are noisier; shrink full/test scores toward
    # the neutral 0.5 anchor.  Proxy screens and verified targets stay raw.
    "pieces": 0.80,
    "go": 0.80,
}


def family_reliability_factor(
    family: str,
    fidelity: str,
    reliability: Mapping[str, Any] | None = None,
) -> float:
    """Reliability shrinkage factor for reduced-profile families."""
    if str(fidelity) in ("verified", "proxy"):
        return 1.0
    table = reliability if reliability is not None else DEFAULT_FAMILY_RELIABILITY
    try:
        factor = float(table.get(str(family), 1.0))
    except (TypeError, ValueError):
        factor = 1.0
    if factor != factor:  # NaN
        factor = 1.0
    return max(0.0, min(1.0, factor))


def apply_family_reliability(score: float, factor: float) -> float:
    """Shrink a reduced-profile score toward 0.5 by ``factor`` (1.0 = no-op)."""
    value = max(0.0, min(1.0, float(score)))
    factor = max(0.0, min(1.0, float(factor)))
    if factor == 1.0:
        return value
    return max(0.0, min(1.0, 0.5 + factor * (value - 0.5)))


def calibration_metadata(
    *,
    weights: Mapping[str, float],
    planning_weight: float,
    confidence_z: float,
    interesting_threshold: float,
    score_lcb: bool,
    family: str,
    fidelity: str,
    family_reliability: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "version": CALIBRATION_VERSION,
        "weights": {str(k): float(v) for k, v in weights.items()},
        "planning_weight": float(planning_weight),
        "confidence_z": float(confidence_z),
        "interesting_threshold": float(interesting_threshold),
        "verified_good_threshold": float(DEFAULT_VERIFIED_GOOD_THRESHOLD),
        "score_lcb": bool(score_lcb),
        "family": str(family),
        "fidelity": str(fidelity),
        "family_reliability": family_reliability_factor(
            family, fidelity, family_reliability
        ),
    }
