"""Four S4000 cards; finalized manifests and exposure budget supplied by the run."""

from kohakuengine import use_config

use_config("recipes_full_musa_2xs4000.py")

RUN_NAME = "full-musa-4xs4000"
DEVICES = [0, 1, 2, 3]
GRAD_ACC = 2
SEED = 3407
STEPS = 0  # Replace with ceil(12 * finalized_train_count / 8).
SCHEDULE = {"mode": "cosine", "warmup": 0, "end": -1, "min_value": 0.1}
SAVE_EVERY = 0  # Replace with the manifest-derived checkpoint interval.
KEEP_LAST = 2
FINAL_CHECKPOINT = True
SAVE_FORMAT = "both"
