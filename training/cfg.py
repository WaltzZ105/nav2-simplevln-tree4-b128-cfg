"""The only experimental change to the HKU treatment is instruction dropout."""
from functools import lru_cache
import random
from training.memory import SYSTEM, PROMPT

SEED = 20261225
GUIDANCE = 1.5
POLICY = "tree4-cfg-drop10-seed20261225-null-empty-v1"
# Keep the historical 320-row source blocks, not the new optimizer boundaries.
from batch_plan import SAMPLES, BATCH, N_STEPS
PHYSICAL = 320
MASK_SHA = "e310858d268ffa930e91d10503ca87b26d62e8aa50fc5cceb4c1900362273b7c"
CFG_SIGNATURE = dict(cfg_policy=POLICY, guidance=GUIDANCE, cfg_mask_u8_sha256=MASK_SHA)
TOTAL = 9039


@lru_cache(maxsize=128)
def drops(step):
    if not 0 <= step < TOTAL:
        raise IndexError(step)
    # Source8 uses the first 152 slots of the last update. The rest are masked.
    valid = 152 if step == TOTAL - 1 else 320
    return frozenset(random.Random(SEED + step).sample(range(valid), round(valid / 10)))


def is_null(slot):
    if slot < 0 or slot >= N_STEPS * BATCH:
        raise IndexError(slot)
    step, j = divmod(int(slot), PHYSICAL)
    return j in drops(step)


def null_messages(count):
    if count not in (2, 5, 9):
        raise ValueError("Unexpected number of SimpleVLN frames")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT.format("<image>" * (count - 1), "<image>", "")},
    ]


def guided(hc, hu):
    if hc.shape != hu.shape or hc.shape[-1] != 512:
        raise ValueError("Expected corresponding 512-cell heatmaps")
    return hc.float() + (GUIDANCE - 1.0) * (hc.float() - hu.float())

def count_at(update):
    """Zero-based optimizer update, after reblocking the original boolean stream."""
    if not 0 <= update < N_STEPS:
        raise IndexError(update)
    return sum(is_null(update * BATCH + j) for j in range(BATCH))


@lru_cache(maxsize=1)
def checked_mask():
    import hashlib
    import numpy as np
    mask = np.fromiter(map(is_null, range(N_STEPS * BATCH)), dtype="u1", count=N_STEPS * BATCH)
    if (hashlib.sha256(mask).hexdigest() != MASK_SHA or int(mask.sum()) != 289231
            or mask[SAMPLES:].any()):
        raise ValueError("Instruction mask differs from the verified reference. Check Python RNG/version.")
    mask.flags.writeable = False
    return mask.reshape(N_STEPS, BATCH)


def check_batch(audit, expected, update):
    """Validate a whole DP group without relying on rank or microbatch order."""
    import numpy as np
    if audit.shape != (3, BATCH) or not 0 <= update < N_STEPS:
        raise ValueError("Invalid slot audit")
    slots, rows, flags = audit[:, np.argsort(audit[0])]
    if (not np.array_equal(slots, np.arange(update * BATCH, (update + 1) * BATCH))
            or not np.array_equal(rows, expected)
            or not np.array_equal(flags, checked_mask()[update])
            or np.any(flags[rows < 0])):
        raise ValueError(f"CFG training stream mismatch at update {update + 1}")
    return int(flags.sum())
