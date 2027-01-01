"""Export trained checkpoints for browser inference on the play page.

The saved checkpoints are PyTorch payloads (``model_config``, ``state_dict``,
``program`` and ``seed``).  Browser play cannot run PyTorch, so the checkpoint
is serialised to a compact JSON payload containing rounded weights plus the
static feature metadata (rule-context vector, channel/scalar layout) that the
JavaScript forward pass in ``play_page.py`` needs to reproduce
``PolicyValueNet`` exactly.
"""

from __future__ import annotations

import os
from typing import Any

from autogamer.engine import compile_rules
from autogamer.learn.features import _scalar_dim, rule_context_features
from autogamer.rules.program import canonical_program, program_hash

PLAY_MODEL_FORMAT = "autogamer.play-model"
PLAY_MODEL_VERSION = 1

_MODEL_WEIGHT_KEYS = (
    "type_bias",
    "encoder.0.weight",
    "encoder.0.bias",
    "encoder.2.weight",
    "encoder.2.bias",
    "cell_proj.weight",
    "cell_proj.bias",
    "context_proj.weight",
    "context_proj.bias",
    "place_head.weight",
    "place_head.bias",
    "q_proj.weight",
    "k_proj.weight",
    "src_bias.weight",
    "src_bias.bias",
    "dst_bias.weight",
    "dst_bias.bias",
    "value_head.0.weight",
    "value_head.0.bias",
    "value_head.2.weight",
    "value_head.2.bias",
)


def _round_floats(value: Any, sig: int = 8) -> Any:
    """Recursively round nested lists of floats to ``sig`` significant digits."""
    if isinstance(value, list):
        return [_round_floats(v, sig) for v in value]
    if isinstance(value, float):
        if value == 0.0:
            return 0.0
        return float(f"{value:.{sig}g}")
    return value


def _tensor_to_list(tensor: Any) -> Any:
    return tensor.detach().cpu().float().tolist()


def play_model_features(program: dict[str, Any]) -> dict[str, Any]:
    """Static feature-layout metadata for the JavaScript feature builder."""
    prog = canonical_program(program)
    compiled = compile_rules(prog)
    ctx = rule_context_features(compiled)
    piece_mode = bool(getattr(compiled, "piece_mode", False))
    return {
        "width": int(compiled.w),
        "height": int(compiled.h),
        "topology": str(getattr(compiled, "topology", "square")),
        "channels": int(compiled.feature_channels),
        "scalar_dim": int(_scalar_dim(compiled)),
        "piece_count": int(len(compiled.piece_ids)) if piece_mode else 1,
        "has_resources": bool(getattr(compiled, "has_piece_resources", False)),
        "piece_cooldowns": (
            [int(v) for v in compiled.piece_cooldowns] if piece_mode else []
        ),
        "piece_max_uses": (
            [int(v) for v in compiled.piece_max_uses] if piece_mode else []
        ),
        "context": [float(v) for v in ctx],
        "action_points": int(getattr(compiled, "action_points", 1) or 1),
        "phase_count": int(getattr(compiled, "phase_count", 1) or 1),
        "tempo_mode": str(getattr(compiled, "mode", "")) == "tempo",
        "reserve": bool(getattr(compiled, "reserve_enabled", False)),
        "reserve_initial": [int(v) for v in getattr(compiled, "reserve_initial", (0, 0))],
        "chain_capture": bool(getattr(compiled, "chain_capture", False)),
        "max_turns": int(compiled.max_turns),
    }


def load_checkpoint_payload(path: str) -> dict[str, Any]:
    """Load a saved training checkpoint (``torch.save`` payload) safely enough."""
    import torch

    if not os.path.isfile(path):
        raise FileNotFoundError(f"model checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt file / not a torch checkpoint
        raise ValueError(f"could not load model checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"model checkpoint {path} has an unexpected format")
    if "state_dict" not in payload or "model_config" not in payload:
        raise ValueError(
            f"model checkpoint {path} is missing 'state_dict' or 'model_config'"
        )
    return payload


def export_play_model(
    checkpoint_path: str,
    program: dict[str, Any],
    label: str = "",
) -> dict[str, Any]:
    """Return the JSON-serialisable play-page payload for a checkpoint."""
    payload = load_checkpoint_payload(checkpoint_path)
    prog = canonical_program(program)
    p_hash = program_hash(prog)
    ckpt_program = payload.get("program")
    if ckpt_program is not None:
        ckpt_hash = program_hash(canonical_program(ckpt_program))
        if ckpt_hash != p_hash:
            raise ValueError(
                f"model checkpoint {checkpoint_path} was trained for program "
                f"{ckpt_hash}, not {p_hash}"
            )

    config = dict(payload.get("model_config") or {})
    features = play_model_features(prog)
    if int(config.get("in_channels", 0)) != features["channels"]:
        raise ValueError(
            "model checkpoint input channels do not match the rule program features"
        )
    if int(config.get("scalar_dim", 0)) != features["scalar_dim"]:
        raise ValueError(
            "model checkpoint scalar inputs do not match the rule program features"
        )
    for key in ("width", "height", "channels", "emb", "hidden", "qk_dim"):
        if key not in config:
            raise ValueError(f"model checkpoint config is missing {key!r}")
    if int(config["width"]) != features["width"] or int(config["height"]) != features["height"]:
        raise ValueError(
            "model checkpoint board size does not match the rule program"
        )

    state = payload["state_dict"]
    missing = [k for k in _MODEL_WEIGHT_KEYS if k not in state]
    if missing:
        raise ValueError(
            "model checkpoint state_dict is missing weights: " + ", ".join(missing)
        )
    weights = {
        key: _round_floats(_tensor_to_list(state[key])) for key in _MODEL_WEIGHT_KEYS
    }
    seed = payload.get("seed")
    return {
        "format": PLAY_MODEL_FORMAT,
        "version": PLAY_MODEL_VERSION,
        "model_config": config,
        "features": features,
        "weights": weights,
        "program_hash": p_hash,
        "seed": seed,
        "label": label or os.path.basename(checkpoint_path),
    }
