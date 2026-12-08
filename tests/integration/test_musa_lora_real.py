"""A short LoRA run on real MOSS weights and the supplied dataset on MUSA."""

import json
import math

import pytest
import torch
from safetensors import safe_open

from kohakumoss.training.checkpoint.io import load_rng
from kohakumoss.training.entry import run
from tests.integration.conftest import real_knobs

pytestmark = [pytest.mark.musa, pytest.mark.real_weights, pytest.mark.slow]


def test_real_musa_lora(weights_root, dataset_slice, tmp_path):
    root = weights_root / "base" if (weights_root / "base").is_dir() else weights_root
    knobs = real_knobs(
        weights_root,
        dataset_slice,
        tmp_path,
        device="musa",
        WEIGHTS=str(root),
        PRECISION="bf16",
        ALGO="lora",
        DIM=8,
        ALPHA=8.0,
        COMPILE="off",
        TUNE="off",
        MEMORY_PROFILE="balanced",
        MEMORY_OVERRIDES={"stream": "off", "base_precision": "compute"},
        TEXT_ENCODE={"memory": "auto", "ahead": 1},
        VAE_ENCODE={"memory": "auto", "compile": "off", "ahead": 1},
        MAX_SAMPLES=4,
        TARGET_AREA=256 * 256,
        MAX_TOKENS=2048,
        NUM_WORKERS=0,
        SAVE_EVERY=1,
        FINAL_CHECKPOINT=True,
    )
    state = run(knobs)
    assert state.step == 3 and state.nonfinite == state.skipped == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert all(
        math.isfinite(row["loss"])
        and math.isfinite(row["grad_norm"])
        and row["grad_norm"] > 0
        and row["vram_peak_alloc"] > 0
        for row in rows
    )
    checkpoint = tmp_path / "run" / "checkpoints" / "step_00000003"
    assert (checkpoint / "rng.0.pt").is_file()
    assert 0 in load_rng(checkpoint, 0)["musa"]
    exports = list((tmp_path / "run" / "export").glob("*.safetensors"))
    assert exports
    with safe_open(checkpoint / "trainable.safetensors", framework="pt") as tensors:
        assert tensors.keys()
        assert all(
            torch.isfinite(tensors.get_tensor(key)).all() for key in tensors.keys()
        )
