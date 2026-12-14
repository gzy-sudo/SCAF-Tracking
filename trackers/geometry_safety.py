"""Domain checks only: never clip, swap corners, or repair a UKF state."""
import math

import numpy as np

GEOMETRY_SAFETY_VERSION = "positive_extent_v2"


def prediction_state_is_valid(x):
    state = np.asarray(x).reshape(-1)
    if len(state) < 5 or not np.isfinite(state[:5]).all():
        return False
    cx, cy, area, _, aspect = map(float, state[:5])
    if area <= 0 or aspect <= 0:
        return False
    product = area * aspect
    if not math.isfinite(product) or product <= 0:
        return False
    width = math.sqrt(product)
    height = area / width
    return (math.isfinite(height) and height > 0
            and all(math.isfinite(v) for v in (cx - width / 2, cx + width / 2,
                                               cy - height / 2, cy + height / 2)))


def valid_xyxy_rows(boxes):
    boxes = np.asarray(boxes)
    if boxes.ndim != 2 or boxes.shape[1] < 4:
        raise ValueError(f"Expected Nx4+ boxes, got {boxes.shape}")
    return (np.isfinite(boxes[:, :4]).all(axis=1)
            & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))


def prediction_rows_mask(rows):
    rows = np.asarray(rows)
    return valid_xyxy_rows(rows) & np.isfinite(rows).all(axis=1)
