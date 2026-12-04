"""Single MTT S4000 LoRA with BF16 weights and eager kernels."""

from kohakuengine import use_config

use_config("../_base/base_lora.py")
use_config("../weights/weights_hf.py")

RUN_NAME = "lora-musa-s4000"
PRECISION = "bf16"
COMPILE = "off"
TUNE = "off"
PARALLEL = "none"
DEVICES = [0]
MEMORY_PROFILE = "balanced"
MEMORY_OVERRIDES = {"stream": "off", "base_precision": "compute"}
TEXT_ENCODE = {"memory": "auto", "ahead": 1}
VAE_ENCODE = {"memory": "auto", "compile": "off", "ahead": 1}
LATENT_CACHE = "online"
TEXT_CACHE = "online"
