"""The local accelerator as `kohakumoss-config new` sees it: kind, VRAM, bf16, count."""

from dataclasses import dataclass

from kohakumoss_common.units import gib
from kohakumoss_kernels.hardware.arch import arch_of
from kohakumoss_kernels.hardware.current import device_module
from kohakumoss_kernels.hardware.runtime import default_type


@dataclass(frozen=True)
class Accelerator:
    kind: str  # "cuda" | "xpu" | "musa" | "cpu"
    vram_gib: float  # device 0, exact (presets.holds applies the tolerance)
    bf16: bool
    count: int


def detect() -> Accelerator:
    """Device 0 of the first accelerator kind present, else the CPU."""
    kind = default_type()
    if kind != "cpu":
        mod = device_module(kind)
        props = mod.get_device_properties(0)
        return Accelerator(
            kind,
            gib(props.total_memory),
            arch_of(f"{kind}:0").has_bf16,
            mod.device_count(),
        )
    return Accelerator("cpu", 0.0, False, 0)
