"""Binary peak ablation. Apply after the unchanged source decoder and integrity checks."""
import numpy as np

POLICY = "tree4-r2-all-exact-peaks-heat-and-action-v1"


def peak_targets(y):
    """All unit peaks survive, including ties and multiple valid branches."""
    heat = y["heat"]
    real = bool(y["real"])
    if heat.shape != (512,) or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() != 1:
        raise ValueError("Expected a Q512 heatmap with a normalized peak")
    if not np.array_equal(y["mask"], (heat > 0.30) & real):
        raise ValueError("Expected the decoded source action mask, with padding excluded")
    peaks = (heat == 1.0) & real
    action = np.zeros_like(y["action"])
    action[peaks] = y["action"][peaks]
    return dict(y, heat=peaks.astype(heat.dtype), mask=peaks, action=action)
