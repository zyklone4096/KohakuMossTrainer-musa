# MUSA on MTT S4000

The initial MUSA port targets one Linux MTT S4000 with a vendor-matched PyTorch and
torch_musa installation. The development environment uses torch 2.11.0.post1 and
torch_musa 2.11.0.post1. CUDA and XPU extras retain their torch >=2.13,<2.15 requirement;
the base package accepts >=2.11,<2.15 for the vendor build.

Install the driver and matching vendor wheels before installing KohakuMoss. Activate
that Python environment and run `bash scripts/install/install_musa.sh`. The helper
checks device availability and constrains the installed torch, torch_musa, Triton,
torchvision and torchaudio versions during dependency resolution. `MUSA_PYTHON` selects
a different Python executable. Do not use the CUDA/XPU install helpers for MUSA.

MUSA is registered by importing the optional torch_musa package when the hardware
package loads. Device detection, streams, events, pinned host allocation, memory
accounting, autocast and checkpoint RNG state use `torch.musa`. No CUDA API aliases
are installed by KohakuMoss. Vendor images may already expose CUDA compatibility
aliases; detection prefers the native MUSA type. MUSA kernel resolution selects the eager reference implementations;
packed attention uses one PyTorch SDPA call per segment and preserves sample boundaries.
LyCORIS auto selection uses its torch backend. `kohakumoss-config new train` on a MUSA
host writes eager settings and a single training device; its paired data config uses
native MUSA encoders.

Use `configs/moss/recipes/recipes_lora_musa_s4000.py` with official BF16 HF weights.
Set `WEIGHTS` and `DATASETS` to your paths. The recipe keeps the DiT resident with block
checkpointing and places encoders automatically. Online caches populate during training:

```bash
uvx hf download OpenMOSS-Team/MOSS-Image-Base --local-dir models/MOSS-Image-Base
kogine run scripts/train/moss.py --config configs/moss/recipes/recipes_lora_musa_s4000.py
```

Keep `COMPILE='off'`, `TUNE='off'`, `PARALLEL='none'` and BF16/FP16 compute weights.
Custom Triton/TileLang kernels, FP8/INT8 compute, bitsandbytes optimizers and multi-device
training are outside the validated scope of this initial port. MCCL device/backend
selection is present, but the trainer rejects parallel MUSA layouts until their engines
are verified. Use a working SOCKS dependency for the HF CLI when the host uses a SOCKS
proxy (`uvx --with socksio hf ...`).

Validation on an S4000 passed 132 related model-free tests and a real MOSS-Image-Base
LoRA integration. All eight official weight files were checked against their SHA-256
hashes and shard indexes. The integration used a supplied captioned dataset, BF16,
rank 8, a 256x256 target area, a 2048-token budget and three steps. Every loss and
gradient norm was finite and positive, with zero skipped or nonfinite steps; MUSA RNG
checkpoints and a ComfyUI LoRA export were written and read successfully.

The training rows reported maxima of 25.62 GiB allocated, 25.91 GiB reserved and
28.69 GiB device use. The entire integration took 42.33 seconds; the three step times
were 3.91, 3.19 and 3.78 seconds. This is a correctness smoke test. Longer training,
native resolutions and multi-card performance have not been measured. The vendor SDPA
implementation warns that text/VAE head dimensions 256/512 cannot use its FlashAttention
path and falls back to a supported implementation.

DDP with MCCL is a candidate for a subsequent multi-card port. Backend/device selection
is implemented, but the current recipe and validation reject parallel MUSA layouts.
At least two MUSA cards are required to verify collectives, gradient reduction, data
sharding and checkpoint resume before enabling that path. FSDP2 and pipeline engines
require separate integration checks.
