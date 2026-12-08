"""Checkpoint restore retains rank-local counters and measures only resumed work."""

import json

import pytest
import torch

from kohakumoss.parallel.telemetry.report import RankReport
from kohakumoss.training.checkpoint.io import capture_rng, load_rng, save_rng
from kohakumoss.training.checkpoint.manager import CheckpointManager
from kohakumoss.training.state import TrainState

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_restores_rank_local_loader_and_counts(tmp_path, legacy):
    shared = {"loader": {"start": 12}, "samples": 12, "tokens": 345, "world": 2}
    own = {"loader": {"start": 14}, "samples": 12, "tokens": 678, "world": 2}
    manager = CheckpointManager(tmp_path, keep_last=1)
    path = manager.save(
        3,
        {
            "trainable": {"weight": torch.ones(4)},
            "ema": {},
            "optim": {},
            "step_rng": {},
            "state": shared,
        },
    )
    assert load_rng(path, 0)["rank_state"] == shared
    rng = capture_rng({})
    if not legacy:
        rng["rank_state"] = own
    save_rng(path, 1, rng)
    peer = CheckpointManager(tmp_path, keep_last=1, rank=1, is_main=False)
    loaded = peer.load(path)
    assert loaded["state"] == {**(shared if legacy else own), "step": 3}


def test_resumed_rank_report_excludes_checkpoint_work(tmp_path):
    report = RankReport(
        1, str(tmp_path), 0, 1, 1, "cpu", lambda *args: 0.0, 1.0, [], last=99
    )
    state = TrainState(step=3, samples=12, tokens=345, text_tokens=23, joint_sq=200)
    report.resume_at(state)
    state.step += 1
    state.samples += 4
    state.tokens += 100
    state.text_tokens += 10
    state.joint_sq += 100
    report.on_step_end(state, None)
    row = json.loads((tmp_path / "rank0.jsonl").read_text())
    assert row["steps"] == 1
    assert row["samples"] == 4
    assert row["tokens"] == 100
