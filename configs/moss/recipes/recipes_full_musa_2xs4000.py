"""Two S4000 cards: full BF16 finetune, fp32 host AdamW, global batch eight.

Set WEIGHTS, DATASETS (a finalized manifest-derived training directory), CACHE_DIR,
STEPS and SCHEDULE in the user config. Build both offline caches before training.
The short hardware acceptance used constant LR; formal training needs its own budget.
"""

from kohakuengine import use_config

use_config("../_base/base_full.py")
use_config("../weights/weights_hf.py")

RUN_NAME = "full-musa-2xs4000"
TRAIN_TEXT_REFINER = True
PRECISION = "bf16"
COMPILE = "off"
TUNE = "off"
PARALLEL = "ddp"
DEVICES = [0, 1]
DIST_BACKEND = "mccl"
DDP_BACKEND = "kohakumoss"
DDP_REDUCE_DTYPE = "fp32"
MEMORY_PROFILE = "ckpt-resident-actoff-optstream-gradoff"
MEMORY_OVERRIDES = {
    "base_precision": "compute",
    "fused_step": False,
    "pinned": False,
}
OPTIMIZER = "adamw"
LR = 2e-6
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01
WD_RULES = "moss"
DECAY_TO_ONE = False
GRAD_CLIP = 1.0
EMA = 0.0
SCHEDULE = {"mode": "constant", "warmup": 0, "end": -1}
STEPS = 4
SAVE_EVERY = 3
KEEP_LAST = 1
FINAL_CHECKPOINT = False
SAVE_FORMAT = "both"
CHECKPOINT_EXPORT = False

RESOLUTION_MODE = "bucket"
TARGET_AREA = 1024 * 1024
SIZE_STEP = 16
UPSCALE = "never"
CROP = "center"
BATCHING = "count"
BATCH_SIZE = 1
MAX_SAMPLES = 1
GRAD_ACC = 4
TOKEN_BUDGET = "exact"
MAX_TOKENS = 8192
MAX_TEXT_TOKENS = 512
OVERLONG = "drop"
CAPTION = {
    "template": "tags",
    "shuffle": False,
    "tag_dropout": 0.0,
    "group_dropout": 0.0,
    "underscores": False,
    "unescape": False,
    "keep": [],
}
CAPTION_VARIANTS = 1
TEXT_DROP = 0.05
FLIP = False
LATENT_CACHE = "offline"
TEXT_CACHE = "offline"
CACHE_DTYPE = "bf16"
VAE_DTYPE = "bf16"
TEXT_ENCODE = {"memory": "resident", "dtype": "bf16", "precision": "compute"}
VAE_ENCODE = {"memory": "resident", "compile": "off"}
NUM_WORKERS = 0
DATA_SCAN_WORKERS = 0
SAMPLE_EVERY = 0
SAMPLE_AT_START = False
VALIDATE_EVERY = 0
