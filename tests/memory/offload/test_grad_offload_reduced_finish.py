"""Reduced gradients stored back on the host must not be delivered a second time."""

import pytest
import torch
import torch.distributed as dist

from kohakumoss.offload.optim.grad import GradOffload
from kohakumoss.parallel.ddp import AsyncReducer

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("missing_last", [False, True])
def test_reduced_host_sum_is_finished_once(tmp_path, missing_last):
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
    grads = GradOffload(params, pinned=False)
    reducer = AsyncReducer("cpu", bucket_bytes=16)
    final = reducer.reduced(params, grads.store)
    try:
        grads.start(False)
        sum((p * 2).sum() for p in params).backward()
        reducer.start(True)
        grads.start(True, final)
        live = params[1:] if missing_last else params
        sum((p * 3).sum() for p in live).backward()
        grads.finish_unhooked()
        reducer.finish()
        grads.drain()
        expected = [2 if missing_last else 5, 5]
        for p, value in zip(params, expected):
            torch.testing.assert_close(grads.host[p], torch.full((4,), float(value)))
            assert p.grad is None
    finally:
        grads.remove()
        grads.close()
        dist.destroy_process_group()
