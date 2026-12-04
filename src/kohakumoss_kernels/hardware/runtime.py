"""Optional accelerator registration and the default device type."""

import importlib
import importlib.util

import torch

if importlib.util.find_spec("torch_musa") is not None:
    importlib.import_module("torch_musa")


def default_type() -> str:
    """The first available accelerator type, else cpu."""
    for kind in ("musa", "cuda", "xpu"):
        mod = getattr(torch, kind, None)
        if mod is not None and mod.is_available():
            return kind
    return "cpu"
