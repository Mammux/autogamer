"""Training/inference device selection (CPU, CUDA/ROCm, MPS, XPU, DirectML).

DirectML is the practical PyTorch path for AMD GPUs on Windows: installing
``torch-directml`` registers a ``privateuseone`` device that works with
convolutional and linear networks.  Other backends use standard PyTorch device
strings.  ``auto`` (the default, or ``$AUTOGAMER_DEVICE``) picks the first
available accelerator and falls back to CPU.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def _load_directml() -> Any | None:
    try:
        import torch_directml  # type: ignore[import-not-found]
    except Exception:
        return None
    return torch_directml


def _directml_count(td: Any) -> int:
    try:
        fn = getattr(td, "device_count", None)
        if callable(fn):
            return int(fn())
    except Exception:
        pass
    try:
        fn = getattr(td, "is_available", None)
        if callable(fn) and bool(fn()):
            return 1
    except Exception:
        pass
    try:
        return 1 if td.device(0) is not None else 0
    except Exception:
        return 0


def _directml_device(td: Any, index: int = 0) -> torch.device:
    try:
        return td.device(int(index))
    except TypeError:
        return td.device()


def _directml_name(td: Any, index: int) -> str:
    try:
        fn = getattr(td, "device_name", None)
        if not callable(fn):
            return ""
        return str(fn(int(index))).replace("\x00", "").strip()
    except Exception:
        return ""


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    try:
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def _xpu_available() -> bool:
    try:
        xpu = getattr(torch, "xpu", None)
        return bool(xpu is not None and xpu.is_available())
    except Exception:
        return False


def _parse_directml_index(spec: str) -> int:
    if ":" not in spec:
        return 0
    try:
        return int(spec.split(":", 1)[1])
    except ValueError as exc:
        raise ValueError(f"invalid DirectML device {spec!r}") from exc


def resolve_device(spec: str | None = None) -> torch.device:
    """Resolve a device spec (``auto``/cpu/cuda/mps/xpu/dml) to a torch device."""
    raw = spec
    if raw is None or str(raw).strip() == "" or str(raw).strip().lower() == "auto":
        raw = os.environ.get("AUTOGAMER_DEVICE") or "auto"
    s = str(raw).strip().lower()
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        if _xpu_available():
            return torch.device("xpu")
        td = _load_directml()
        if td is not None and _directml_count(td) > 0:
            return _directml_device(td, 0)
        return torch.device("cpu")

    if s in ("dml", "directml") or s.startswith("dml:") or s.startswith("directml:"):
        index = _parse_directml_index(s)
        td = _load_directml()
        if td is None:
            raise RuntimeError(
                "DirectML device requested but torch-directml is not installed; "
                "install it with `pip install torch-directml`"
            )
        count = _directml_count(td)
        if count <= 0:
            raise RuntimeError("torch-directml is installed but no DirectML device is available")
        if index < 0 or index >= count:
            raise ValueError(f"DirectML device index {index} out of range (available: {count})")
        return _directml_device(td, index)

    try:
        dev = torch.device(s)
    except Exception as exc:
        raise ValueError(
            f"unknown device {spec!r}; use auto, cpu, cuda[:N], mps, xpu or dml[:N]"
        ) from exc

    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but CUDA is not available "
                "(install a CUDA/ROCm PyTorch build, or use --device cpu)"
            )
        idx = dev.index if dev.index is not None else 0
        if idx < 0 or idx >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {idx} out of range")
        return dev
    if dev.type == "mps":
        if not _mps_available():
            raise RuntimeError("MPS device requested but MPS is not available")
        return dev
    if dev.type == "xpu":
        if not _xpu_available():
            raise RuntimeError("XPU device requested but XPU is not available")
        return dev
    if dev.type == "privateuseone":
        td = _load_directml()
        if td is None:
            raise RuntimeError(
                "privateuseone device requested but torch-directml is not installed"
            )
        return _directml_device(td, dev.index or 0)
    if dev.type == "cpu":
        return dev
    raise ValueError(
        f"unsupported device {spec!r}; use auto, cpu, cuda[:N], mps, xpu or dml[:N]"
    )


def device_key(device: torch.device) -> str:
    """Stable short identifier used in records and cache fingerprints."""
    if device.type == "privateuseone":
        return f"dml:{device.index if device.index is not None else 0}"
    if device.type in ("cuda", "xpu"):
        idx = device.index if device.index is not None else 0
        return f"{device.type}:{idx}"
    return device.type


def describe_device(device: torch.device) -> str:
    """Human-readable device label, e.g. ``dml:0 (AMD Radeon RX 5700 XT)``."""
    key = device_key(device)
    name = ""
    try:
        if device.type == "cuda":
            name = str(torch.cuda.get_device_name(device))
        elif device.type == "xpu":
            name = str(torch.xpu.get_device_name(device))
        elif device.type == "privateuseone":
            td = _load_directml()
            if td is not None:
                name = _directml_name(td, device.index if device.index is not None else 0)
    except Exception:
        name = ""
    return f"{key} ({name})" if name else key


def model_device(model: Any) -> torch.device:
    """Return the device holding a model's parameters/buffers (CPU if empty)."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        pass
    try:
        return next(model.buffers()).device
    except StopIteration:
        return torch.device("cpu")


def device_rows() -> list[tuple[str, bool, str]]:
    """Probe backends for the ``autogamer devices`` CLI command."""
    rows: list[tuple[str, bool, str]] = [
        ("cpu", True, "always available"),
    ]
    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        names = []
        for i in range(int(torch.cuda.device_count())):
            try:
                names.append(str(torch.cuda.get_device_name(i)))
            except Exception:
                names.append(f"cuda:{i}")
        cuda_detail = ", ".join(f"cuda:{i} {n}" for i, n in enumerate(names))
    else:
        cuda_detail = "not available (needs a CUDA or ROCm PyTorch build)"
    rows.append(("cuda", cuda_ok, cuda_detail))
    mps_ok = _mps_available()
    rows.append(("mps", mps_ok, "available" if mps_ok else "not available"))
    xpu_ok = _xpu_available()
    rows.append(("xpu", xpu_ok, "available" if xpu_ok else "not available"))
    td = _load_directml()
    if td is None:
        rows.append(
            (
                "dml",
                False,
                "torch-directml not installed (AMD GPUs on Windows: `pip install torch-directml`)",
            )
        )
    else:
        count = _directml_count(td)
        if count <= 0:
            rows.append(("dml", False, "torch-directml installed but no DirectML device found"))
        else:
            names = []
            for i in range(count):
                label = _directml_name(td, i) or f"device {i}"
                names.append(f"dml:{i} {label}")
            rows.append(("dml", True, ", ".join(names)))
    return rows


__all__ = [
    "describe_device",
    "device_key",
    "device_rows",
    "model_device",
    "resolve_device",
]
