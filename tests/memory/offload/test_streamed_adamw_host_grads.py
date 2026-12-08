"""Streamed AdamW consumes current host sums without restoring device gradients."""

import pytest
import torch

from kohakumoss.offload.optim.gpu_adamw import HostStateAdamW
from kohakumoss.offload.optim.grad import GradOffload

pytestmark = pytest.mark.cpu


def test_streamed_adamw_uses_only_filled_host_sums():
    params = [torch.nn.Parameter(torch.ones(4)) for _ in range(2)]
    reference = torch.nn.Parameter(torch.ones(4))
    hyper = dict(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    expected = torch.optim.AdamW([reference], **hyper, foreach=False)
    offload = GradOffload(params, pinned=False)
    optimizer = HostStateAdamW(params, **hyper, pinned=False)
    optimizer.use_host_grads(offload)
    try:
        for step in range(2):
            offload.start(False)
            (params[0] * (step + 1)).sum().backward()
            offload.drain()
            assert all(p.grad is None for p in params)
            reference.grad = torch.full((4,), float(step + 1))
            expected.step()
            optimizer.step()
            torch.testing.assert_close(params[0], reference, rtol=1e-6, atol=1e-7)
            assert optimizer.steps[id(params[0])].item() == step + 1
            assert optimizer.steps[id(params[1])].item() == 0
            assert torch.equal(params[1], torch.ones(4))
            assert all(p.grad is None for p in params)
            offload.zero()
    finally:
        offload.remove()
        offload.close()


def test_bf16_compute_copy_preserves_small_fp32_master_updates():
    param = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    reference = torch.nn.Parameter(param.detach().float())
    hyper = dict(lr=2e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    expected = torch.optim.AdamW([reference], **hyper, foreach=False)
    offload = GradOffload([param], pinned=False)
    optimizer = HostStateAdamW([param], **hyper, pinned=False)
    optimizer.use_host_grads(offload)
    try:
        for step in range(3):
            offload.start(False)
            (param * (step + 1)).sum().backward()
            offload.drain()
            reference.grad = offload.host[param].clone()
            expected.step()
            optimizer.step()
            master, m, v = optimizer.host[id(param)]
            torch.testing.assert_close(master, reference, rtol=0, atol=1e-7)
            assert master.dtype == m.dtype == v.dtype == torch.float32
            assert torch.equal(param, master.bfloat16())
            assert not torch.equal(master, param.float())
            offload.zero()
    finally:
        offload.remove()
        offload.close()
