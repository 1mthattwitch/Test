"""Geometry for lining a photo up with the reference."""
import math

import numpy as np


def flip_matrix(width: int) -> np.ndarray:
    return np.array([[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def similarity_from_pairs(src_pts, dst_pts) -> np.ndarray:
    """3x3 similarity (rotation + uniform scale + translation) taking src_pts[0], src_pts[1] onto dst_pts[0], dst_pts[1]."""
    (p1, p2), (q1, q2) = [np.asarray(p, float) for p in src_pts], [np.asarray(q, float) for q in dst_pts]
    v, w = p2 - p1, q2 - q1
    if np.hypot(*v) < 1e-6:
        raise ValueError("eyes coincide")
    s = np.hypot(*w) / np.hypot(*v)
    th = math.atan2(w[1], w[0]) - math.atan2(v[1], v[0])
    c, sn = s * math.cos(th), s * math.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    t = q1 - R @ p1
    return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0, 0, 1.0]])


def apply(M: np.ndarray, pts):
    return [list((M @ np.array([x, y, 1.0]))[:2]) for x, y in pts]


def align_to_reference(src_eyes, src_size, ref_eyes, mirrored: bool) -> np.ndarray:
    """Matrix (3x3) that maps source pixels so the eyes land on the reference's eyes.
    If `mirrored` the photo is flipped horizontally first (the 'flip in Photoshop' case)."""
    F = flip_matrix(src_size[0]) if mirrored else np.eye(3)
    eyes = sorted(apply(F, src_eyes), key=lambda p: p[0])      # after a flip the left/right eye swap places
    ref = sorted([list(map(float, e)) for e in ref_eyes], key=lambda p: p[0])
    return similarity_from_pairs(eyes, ref) @ F


def nudge_matrix(canvas, dx=0.0, dy=0.0, scale=1.0, rot=0.0) -> np.ndarray:
    """Manual fine adjustment applied after the alignment, about the canvas centre. dx/dy are fractions of the canvas size."""
    cw, ch = canvas
    cx, cy = cw / 2.0, ch / 2.0
    th = math.radians(rot)
    c, s = scale * math.cos(th), scale * math.sin(th)
    A = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    T2 = np.array([[1, 0, cx + dx * cw], [0, 1, cy + dy * ch], [0, 0, 1.0]])
    return T2 @ A @ T1
