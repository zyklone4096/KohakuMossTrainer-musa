"""MUSA hardware contracts and model-free eager forward/backward checks."""

import pytest
import torch

from kohakumoss.cli.config.hardware import detect
from kohakumoss.encoders.text.forward import TEXT_OPS, probe_args
from kohakumoss.offload.accel import default_type, module, streamed
from kohakumoss.parallel.telemetry.timing import build_clock
from kohakumoss.training.checkpoint.io import capture_rng, restore_rng
from kohakumoss_kernels.backends.eager.attention import remember_bounds
from kohakumoss_kernels.hardware.arch import arch_of
from kohakumoss_kernels.hardware.current import rng_kept, with_index
from kohakumoss_kernels.hardware.device import _rate, query
from kohakumoss_kernels.hardware.memory import mem_info, window
from kohakumoss_kernels.registry import NoImplementationError, resolve

pytestmark = pytest.mark.musa


def test_device_contracts():
    device = with_index("musa")
    assert device.type == "musa" and device.index is not None
    assert streamed(device)
    assert module(device) is torch.musa
    arch = arch_of(device)
    assert arch.kind == arch.name == "musa"
    assert not arch.is_cuda and not arch.has_fp8
    assert query(device).memory_bytes > 0
    free, total = mem_info(device)
    assert 0 < free <= total
    assert default_type() == detect().kind == "musa"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_eager_forward_backward(dtype):
    if dtype == torch.bfloat16 and not arch_of("musa").has_bf16:
        pytest.skip("this card has no BF16")
    x = torch.randn(8, 64, device="musa", dtype=dtype, requires_grad=True)
    norm = resolve("rms_norm", x.device, dtype)
    glu = resolve("situ_glu", x.device, dtype)
    assert norm.backend == glu.backend == "eager"
    with window(x.device) as peak:
        y = glu(norm(x, None, 1e-6))
        y.float().square().mean().backward()
    assert y.device.type == x.grad.device.type == "musa"
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    assert peak.alloc > 0
    with pytest.raises(NoImplementationError, match="MUSA"):
        resolve("rms_norm", x.device, dtype, backend="triton")


def test_packed_attention_boundaries():
    q, k, v = [
        torch.randn(9, 2, 128, device="musa", dtype=torch.float16, requires_grad=True)
        for _ in range(3)
    ]
    cu = torch.tensor([0, 4, 9], device="musa", dtype=torch.int32)
    remember_bounds(cu, [0, 4, 9])
    attention = resolve("attention_varlen", q.device, q.dtype)
    result = attention(q, k, v, cu, 5, 128**-0.5)
    changed_v = v.detach().clone()
    changed_v[4:] += 10
    changed = attention(q, k, changed_v, cu, 5, 128**-0.5)
    torch.testing.assert_close(result[:4], changed[:4], rtol=0, atol=0)
    result.float().square().mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


def test_rng_preservation_and_checkpoint():
    device = with_index("musa")
    state = capture_rng({}, [device])
    expected = torch.rand(32, device=device)
    restore_rng(state, [device])
    with rng_kept([device]):
        torch.rand(128, device=device)
    torch.testing.assert_close(torch.rand(32, device=device), expected, rtol=0, atol=0)


def test_pinned_stream_transfer():
    device = with_index("musa")
    host = torch.arange(128, dtype=torch.float32).pin_memory()
    assert host.is_pinned()
    stream = torch.musa.Stream(device=device)
    with torch.musa.stream(stream):
        copied = host.to(device, non_blocking=True)
        done = torch.musa.Event()
        done.record(stream)
    done.synchronize()
    torch.testing.assert_close(copied.cpu(), host, rtol=0, atol=0)


def test_device_event_timing():
    device = with_index("musa")
    x = torch.randn(512, 512, device=device, dtype=torch.bfloat16)

    def mm():
        return torch.mm(x, x)

    assert _rate(mm, device, 4) > 0
    clock = build_clock(device)
    clock.begin()
    handle = clock.start()
    mm()
    clock.stop("mm", handle)
    clock.end()
    times = clock.read()
    assert times["wall_ms"] >= times["mm_ms"] > 0


@pytest.mark.parametrize("name", TEXT_OPS)
def test_text_encoder_eager_ops(name):
    device = with_index("musa")
    dtype = torch.bfloat16
    op = resolve(name, device, dtype)
    with torch.no_grad():
        result = op(*probe_args(name, device, dtype, {}))
    assert result.device.type == "musa"
    assert torch.isfinite(result).all()
