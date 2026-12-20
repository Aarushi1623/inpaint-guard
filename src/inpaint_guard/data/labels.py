"""Edit map -> per-patch edited fraction (soft targets) and the eval-time binarisation.

Training uses soft targets in [0, 1] with BCE, so a 4 px scratch still produces a
non-zero target even though it covers <30% of every 16 px patch. The >30% cutoff is
applied only for binary patch F1/IoU at eval time, with 20/50% as a sensitivity check.
"""

from __future__ import annotations

import numpy as np

from inpaint_guard.versions import PATCH_SIZE

EVAL_THRESHOLD = 0.30
SENSITIVITY_THRESHOLDS = (0.20, 0.30, 0.50)


def patch_fractions(edit_map: np.ndarray, patch: int = PATCH_SIZE) -> np.ndarray:
    """Mean edit coverage per ``patch``x``patch`` cell. Shape is (ceil(H/p), ceil(W/p)).

    Partial edge patches are averaged over their *valid* pixels only. Padding is not
    counted as unedited, which would otherwise dilute edits touching the border.
    """
    h, w = edit_map.shape
    ph, pw = -(-h // patch), -(-w // patch)
    padded = np.zeros((ph * patch, pw * patch), dtype=np.float64)
    valid = np.zeros_like(padded)
    padded[:h, :w] = edit_map
    valid[:h, :w] = 1.0
    s = padded.reshape(ph, patch, pw, patch).sum(axis=(1, 3))
    v = valid.reshape(ph, patch, pw, patch).sum(axis=(1, 3))
    return (s / v).astype(np.float32)


def binarize(fractions: np.ndarray, threshold: float = EVAL_THRESHOLD) -> np.ndarray:
    return fractions > threshold
