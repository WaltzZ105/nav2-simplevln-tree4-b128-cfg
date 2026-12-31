"""Small deterministic, CPU-only label audit using the actual precomputed training order."""
import json
import numpy as np
from job import name_job
from batch_plan import verified_schedule
from settings import TREE, ORDER
from training.tree4_labels import LabelReader, ROWS, order
from training.cfg import checked_mask


def main():
    name_job()
    if not __debug__:
        raise SystemExit("Use Python without -O")
    schedule = verified_schedule(order(ORDER))
    flags = checked_mask().reshape(-1)
    assert (schedule >= ROWS).sum() == 81712 and (schedule < 0).sum() == 104
    assert flags[schedule >= ROWS].sum() == 7989
    reader = LabelReader(TREE)
    counts = {}
    for source, subset in [('tree', (schedule >= 0) & (schedule < ROWS)), ('recovery', schedule >= ROWS)]:
        for null in (False, True):
            slots = np.flatnonzero(subset & (flags == null))
            sample = slots[np.linspace(0, len(slots) - 1, 32, dtype=int)]
            a = b = multi = 0
            for slot in sample:
                i = int(schedule[slot])
                original = reader.source_targets(i)
                result = reader(i)
                peak = original['heat'] == 1.0
                assert result['real'] and peak.any()
                assert np.array_equal(result['heat'], peak.astype('f'))
                assert np.array_equal(result['mask'], peak)
                assert np.array_equal(result['action'][peak], original['action'][peak])
                assert not result['action'][~peak].any()
                a += int(original['mask'].sum())
                b += int(peak.sum())
                multi += int(peak.sum() > 1)
            counts[source + ('_null' if null else '_text')] = dict(
                rows=len(sample), original_cells=a, peak_cells=b, multiple_peaks=multi)
    pad = reader(-1)
    assert not any(np.asarray(pad[k]).any() for k in ('real','heat','mask','action'))
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
