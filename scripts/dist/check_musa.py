"""Hardware acceptance for MUSA collectives, reducers and streamed AdamW.

Run with the vendor Python: python scripts/dist/check_musa.py --output <directory>.
No model weights or dataset are required. Failures propagate to the launcher.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from kohakumoss.offload.optim.gpu_adamw import HostStateAdamW, fused_adamw
from kohakumoss.parallel.launch import spawn
from kohakumoss.parallel.telemetry.selftest import async_worker, ddp_worker
from kohakumoss.types.plans import ParallelPlan


def collectives(env):
    device, rank, world = env.device, env.rank, env.world
    result = {}
    for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.uint8):
        value = torch.full((8,), rank + 1, dtype=dtype, device=device)
        dist.broadcast(value, 0)
        assert value.eq(1).all().item()
        value.fill_(rank + 1)
        work = dist.all_reduce(value, op=dist.ReduceOp.SUM, async_op=True)
        work.wait()
        assert value.eq(world * (world + 1) // 2).all().item()
        value.fill_(rank + 1)
        dist.reduce(value, 0, op=dist.ReduceOp.SUM)
        if rank == 0:
            assert value.eq(world * (world + 1) // 2).all().item()
        value.fill_(rank + 1)
        full = torch.empty(world * 8, dtype=dtype, device=device)
        dist.all_gather_into_tensor(full, value)
        expected = torch.arange(1, world + 1, device=device).to(dtype)
        assert full.reshape(world, 8).eq(expected[:, None]).all().item()
        full.fill_(rank + 1)
        dist.reduce_scatter_tensor(value, full, op=dist.ReduceOp.SUM)
        assert value.eq(world * (world + 1) // 2).all().item()
        result[str(dtype)] = "passed"
    stream = torch.musa.Stream(device)
    with torch.musa.stream(stream):
        value = torch.full((64,), rank + 1.0, device=device)
        work = dist.all_reduce(value, async_op=True)
        work.wait()
        value.mul_(2)
        event = torch.musa.Event()
        event.record(stream)
    torch.musa.current_stream(device).wait_event(event)
    assert value.eq(world * (world + 1)).all().item()
    flag = torch.tensor(float(rank == world - 1), device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    assert flag.item() == 1
    dist.barrier()
    result["side_stream_event_nonfinite_barrier"] = "passed"
    return result


def optimizer(env):
    group = dict(lr=2e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    generator = torch.Generator().manual_seed(912)
    initial = torch.randn(23, 19, generator=generator)
    reference = torch.nn.Parameter(initial.clone())
    opt = torch.optim.AdamW([reference], **group, foreach=False)
    param = torch.nn.Parameter(initial.to(env.device))
    streamed = HostStateAdamW([param], **group)
    errors = []
    for step in range(4):
        grad = torch.randn(initial.shape, generator=generator)
        reference.grad = grad.clone()
        param.grad = grad.to(env.device)
        opt.step()
        streamed.step()
        streamed.synchronize()
        torch.musa.synchronize(env.device)
        master, m, v = streamed.host[id(param)]
        state = opt.state[reference]
        errors.extend(
            [
                (master - reference.detach()).abs().max().item(),
                (m - state["exp_avg"]).abs().max().item(),
                (v - state["exp_avg_sq"]).abs().max().item(),
            ]
        )
    assert max(errors) < 3e-6, errors
    master, m, v = [t.to(env.device) for t in streamed.host[id(param)]]
    counter = streamed.steps[id(param)].clone()
    before = [t.clone() for t in (master, m, v, counter)]
    fused_adamw(
        master, param.grad, m, v, counter, group, torch.ones((), device=env.device)
    )
    assert all(torch.equal(a, b) for a, b in zip(before, (master, m, v, counter)))
    return {"max_abs_error": max(errors), "found_inf_skip": "passed"}


def worker(env, output):
    root = Path(output)
    results = {
        "rank": env.rank,
        "device": str(env.device),
        "collectives": collectives(env),
        "adamw": optimizer(env),
    }
    for name, fn in (("ddp", ddp_worker), ("async", async_worker)):
        path = str(root / name)
        fn(env, path, micro=4, bucket_bytes=256)
        row = json.loads(Path(f"{path}.{env.rank}.json").read_text())
        assert row["max_err"] < 1e-5 and row["views"], row
        results[name] = row
    torch.musa.synchronize(env.device)
    (root / f"acceptance.{env.rank}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    plan = ParallelPlan(
        kind="ddp", backend="mccl", devices=tuple(args.devices), timeout_s=120
    )
    spawn(worker, plan, args.output, device_type="musa")


if __name__ == "__main__":
    main()
