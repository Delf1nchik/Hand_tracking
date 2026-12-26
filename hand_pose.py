"""Static finger poses in MediaPipe landmark order, independent of the camera axes."""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np


def _straight_enough(a, joint, b, minimum_degrees: float) -> bool:
    # Compare cosines instead of computing an angle for each joint.
    u, v = a - joint, b - joint
    scale = math.sqrt(float(u @ u) * float(v @ v))
    return scale > 1e-12 and u @ v <= scale * math.cos(math.radians(minimum_degrees))


def finger_states(points: np.ndarray, visible: np.ndarray) -> List[Optional[bool]]:
    """Return thumb through pinky. None means insufficient evidence, never a fist.

    All coordinates must use the same units across axes (metres or pixels).
    Rotation and reflection preserve both joint angles and palm-relative distances.
    """
    states: List[Optional[bool]] = [None] * 5
    if not visible[0]:
        return states

    wrist = points[0]
    if visible[[1, 2, 3, 4, 5, 9, 17]].all():
        # A straight thumb resting across the palm is still tucked. Measure
        # outward reach along the pinky-to-index axis, for either hand.
        across = points[5] - points[17]
        width = np.linalg.norm(across)
        palm = np.linalg.norm(points[9] - wrist)
        offset = points[4] - points[5]
        if width > 1e-6 and palm > 1e-6:
            states[0] = bool(
                _straight_enough(points[1], points[2], points[3], 130)
                and _straight_enough(points[2], points[3], points[4], 135)
                and offset @ across > 0.15 * width * palm
                and np.linalg.norm(offset) > 0.40 * palm
            )

    for finger, base in enumerate((5, 9, 13, 17), start=1):
        if not visible[base:base + 4].all():
            continue
        mcp, pip, dip, tip = points[base:base + 4]
        # Check the knuckle too: a finger can be straight but folded at the base.
        states[finger] = bool(
            _straight_enough(wrist, mcp, pip, 100)
            and _straight_enough(mcp, pip, dip, 140)
            and _straight_enough(pip, dip, tip, 125)
        )
    return states
