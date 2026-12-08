# MUSA on MTT S4000

The MUSA port supports single-card LoRA and a resident, full-finetune DDP path on
two or four Linux MTT S4000 cards with a vendor-matched PyTorch and torch_musa installation.
The development environment uses torch 2.11.0.post1 and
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

For the single-card LoRA recipe, keep `COMPILE='off'`, `TUNE='off'`, `PARALLEL='none'`
and BF16/FP16 compute weights. Custom Triton/TileLang kernels, FP8/INT8 compute and
bitsandbytes optimizers remain outside the validated MUSA scope. Use a working SOCKS
dependency for the HF CLI when the host uses a SOCKS
proxy (`uvx --with socksio hf ...`).

Validation on an S4000 passed 132 related model-free tests and a real MOSS-Image-Base
LoRA integration. All eight official weight files were checked against their SHA-256
hashes and shard indexes. The integration used a supplied captioned dataset, BF16,
rank 8, a 256x256 target area, a 2048-token budget and three steps. Every loss and
gradient norm was finite and positive, with zero skipped or nonfinite steps; MUSA RNG
checkpoints and a ComfyUI LoRA export were written and read successfully.

The training rows reported maxima of 25.62 GiB allocated, 25.91 GiB reserved and
28.69 GiB device use. The entire integration took 42.33 seconds; the three step times
were 3.91, 3.19 and 3.78 seconds. These LoRA timings do not predict full-finetune
performance. The vendor SDPA
implementation warns that text/VAE head dimensions 256/512 cannot use its FlashAttention
path and falls back to a supported implementation.

## Two-card full finetune

Use `configs/moss/recipes/recipes_full_musa_2xs4000.py` with official BF16 HF weights
and a manifest-derived training directory. The recipe defaults to four hardware
acceptance updates; set the final dataset, exposure budget and LR schedule before a
formal run. At microbatch one per rank and four accumulated microbatches, global
batch size is eight. The internal text refiner, input/output projections and all
DiT blocks train; external text encoder and VAE outputs must already be cached.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  kogine run scripts/train/moss.py --config configs/moss/recipes/recipes_full_musa_2xs4000.py
```

The supported combination is full BF16 AdamW, `PARALLEL='ddp'`, `DIST_BACKEND='mccl'`,
`DDP_BACKEND='kohakumoss'`, FP32 SUM reduction, resident blocks with block checkpointing,
activation/gradient offload and streamed optimizer state. Keep `fused_step=False` and
`pinned=False`. Large pinned host arenas stalled and failed on the tested vendor
runtime. Pageable MUSA gradient merging uses the current stream to avoid a blocking
H2D copy waiting on a reused side-stream staging slot.

The device holds BF16 compute copies (with KEEP_FP32 modules preserved); authoritative
FP32 masters and both Adam moments stay on the host. Current-step gradient norm and
clipping use the completed host sums; each parameter's gradient enters the optimizer
ring as needed. Parameter broadcast uses bounded chunks. `DECAY_TO_ONE=False` disables
the optional last-block norm pull while retaining normal MOSS weight-decay groups.

Reproduce model-free hardware acceptance with:

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python scripts/dist/check_musa.py \
  --devices 0 1 --output runs/musa-acceptance
```

Both ranks passed FP32/BF16/FP16/uint8 collectives, side-stream/event and nonfinite
agreement, missing-gradient reductions and four-microbatch accumulation. Native MUSA
fused AdamW matched CPU AdamW within 2e-7, including found-inf rollback. An additional
BF16 compute-copy regression verifies that LR 2e-6 updates accumulate in FP32 masters.

The 2026-12-05 full-model acceptance completed 256/512/768 target-side checks and four
updates at target area 1024x1024. All 462 trainable tensors (5,082,308,608 parameters)
had finite gradients, changed sampled values and nonzero FP32 Adam moments. The 16
real images included the longest 380-token caption and non-square buckets; all were
covered without truncation or image-token dropping. External encoders stayed unloaded.
At 1024, allocator peaks were 32.11 GiB allocated and 36.83 GiB reserved; the maximum
reported device use was 39.73 GiB, leaving more than 10% headroom. Updates 2 and 3 took
about 85 seconds; the final update's timing includes checkpoint and full-state hashing.

A complete step-3 checkpoint and both BF16 HF/ComfyUI full-weight exports were written.
Both exports reloaded strictly with all 463 state entries, identical tensor hashes and
identical finite forward outputs for fixed inputs (including packed non-square segments
and a 380-token text sequence). Interrupted-training parity has not been run.

Host states are replicated per rank: budget about 76 GiB per rank before activations,
staging and checkpoint/reload peaks. The tested node has about 1 TiB RAM. Disk capacity
must cover complete optimizer checkpoints, exports and temporary writes; each full
checkpoint includes roughly 57 GiB of optimizer state and 9.6 GiB of trainable weights.
MUSA FSDP/pipeline remain rejected by the trainer.

## Four-card full finetune

Use `configs/moss/recipes/recipes_full_musa_4xs4000.py` with the same memory plan.
It selects four devices and two accumulated microbatches per rank, keeping global
batch size eight. Set `WEIGHTS`, `DATASETS`, `CACHE_DIR`, `STEPS`, the schedule and
checkpoint interval for the intended run; the recipe leaves the step budget unset.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  kogine run scripts/train/moss.py --config configs/moss/recipes/recipes_full_musa_4xs4000.py \
  --set STEPS=3000 --set SAVE_EVERY=250
```

A real full-model four-card run completed more than 3000 optimizer updates at
target area 1024x1024 with this resident BF16/MCCL configuration. Its accepted
step-3000 checkpoint and BF16 ComfyUI DiT export passed tensor-finiteness,
checkpoint-value and reload checks. This validates the four-card training path;
it does not establish linear scaling or interrupted-resume parity.
