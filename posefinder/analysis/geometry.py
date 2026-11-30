"""Pure math helpers (unit-testable, no model dependencies).

Convention: yaw > 0 means the subject turns toward the image's right,
pitch > 0 means looking up, roll > 0 means head tilted clockwise on screen.
Mirroring an image negates yaw and roll (pitch is unchanged).
"""
import math

import numpy as np


def euler_from_matrix(m) -> tuple[float, float, float]:
    """Yaw/pitch/roll in degrees from a MediaPipe 4x4 facial transformation matrix."""
    r = np.asarray(m, dtype=float)[:3, :3]
    # strip scale
    r = r / np.linalg.norm(r, axis=0, keepdims=True)
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(-r[2, 1], r[2, 2])
        yaw = math.atan2(r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(r[1, 2], r[1, 1])
        yaw = math.atan2(r[2, 0], sy)
        roll = 0.0
    # MediaPipe camera space is +y up / +z toward viewer; map to our convention.
    return -math.degrees(yaw), math.degrees(pitch), -math.degrees(roll)


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def angle_diff(a: float, b: float) -> float:
    return abs(wrap180(a - b))


def coarse_yaw_from_pose(nose, ear_l, ear_r, min_vis: float = 0.5):
    """Rough head yaw (degrees, + = toward image right) from pose landmarks when no face mesh is available.

    Each landmark is (x, y, visibility) in image coordinates. Works for profile / strongly turned heads, where one
    ear is hidden. Returns None if the nose is not visible or no ear is.
    """
    nx, _, nv = nose
    if nv < min_vis:
        return None
    vis = [e for e in (ear_l, ear_r) if e[2] >= min_vis]
    if not vis:
        return None
    if len(vis) == 2:
        mid = (vis[0][0] + vis[1][0]) / 2
        half = abs(vis[0][0] - vis[1][0]) / 2
        if half < 1e-6:
            return None
        r = max(-1.0, min(1.0, (nx - mid) / half))
        return math.degrees(math.asin(r))
    # one ear visible: head is near profile; nose sits on the far side of the ear from the back of the head
    ex = vis[0][0]
    return 80.0 if nx > ex else -80.0
