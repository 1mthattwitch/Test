"""Weighted angular distance between a reference pose and candidate photos."""
from dataclasses import dataclass, field

import math

from ..analysis.geometry import angle_diff, wrap180


APPROX_PENALTY = 0.15  # profile estimates are rougher, so rank them below real face-mesh matches


@dataclass
class Criteria:
    # target values (degrees); None = not set
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    gaze_yaw: float | None = None
    gaze_pitch: float | None = None
    body_yaw: float | None = None
    body_roll: float | None = None
    # per-criterion weights; 0 disables
    w_head: float = 1.0
    w_gaze: float = 0.0
    w_body: float = 0.0
    tolerance: float = 25.0  # degrees of error that score 50%
    use_roll: bool = False   # head tilt is fixed by rotating the photo, so it is off by default (a hint is reported)
    w_pitch: float = 0.7     # pitch counts a little less than yaw: it is the less certain angle
    allow_mirror: bool = True
    min_face_px: int = 0
    min_sharpness: float = 0.0


@dataclass
class Match:
    score: float  # 0..1, higher = closer
    mirrored: bool
    detail: dict = field(default_factory=dict)
    face_index: int = 0


def _component(vals, targets, tol):
    diffs = [angle_diff(v, t) for v, t in zip(vals, targets) if t is not None]
    if not diffs:
        return None, {}
    # Euclidean angular distance: a large error on one axis must not be diluted by axes that already match.
    return (sum(d * d for d in diffs) ** 0.5) / tol, diffs


def _score_one(face, body, c: Criteria, mirror: bool):
    sgn = -1.0 if mirror else 1.0
    parts, weights, detail = [], [], {}
    if c.w_head > 0:
        dy = sgn * face.yaw - c.yaw if c.yaw is not None else None
        dp = face.pitch - c.pitch if c.pitch is not None and not face.approx else None
        dr = sgn * face.roll - c.roll if c.roll is not None and not face.approx else None
        terms = [(1.0, dy)] + [(c.w_pitch, dp)] + ([(1.0, dr)] if c.use_roll else [])
        terms = [(w, wrap180(d)) for w, d in terms if d is not None]
        if terms:
            p = math.sqrt(sum((w * d) ** 2 for w, d in terms)) / c.tolerance
            parts.append(p); weights.append(c.w_head)
            detail["head"] = round(math.sqrt(sum((w * d) ** 2 for w, d in terms)), 1)
            if dy is not None: detail["dyaw"] = round(wrap180(dy), 1)
            if dp is not None: detail["dpitch"] = round(wrap180(dp), 1)
            if c.roll is not None and not face.approx:
                detail["rotate"] = round(wrap180(c.roll - sgn * face.roll), 1)  # degrees clockwise to turn the photo
    if c.w_gaze > 0:
        p, d = _component((sgn * face.gaze_yaw, face.gaze_pitch), (c.gaze_yaw, c.gaze_pitch), c.tolerance)
        if p is not None:
            parts.append(p); weights.append(c.w_gaze); detail["gaze"] = round(sum(x * x for x in d) ** 0.5, 1)
    if c.w_body > 0 and body is not None:
        p, d = _component((sgn * body.yaw, sgn * body.roll), (c.body_yaw, c.body_roll), c.tolerance)
        if p is not None:
            parts.append(p); weights.append(c.w_body); detail["body"] = round(sum(x * x for x in d) ** 0.5, 1)
    if not parts:
        return None, detail
    # combine components as a weighted RMS of (error / tolerance); 50% score at exactly one tolerance of error,
    # never a hard 0, so photos that are far off still sort sensibly
    pen = math.sqrt(sum(w * p * p for p, w in zip(parts, weights)) / sum(weights))
    return 1.0 / (1.0 + pen * pen), detail


def best_match(features, c: Criteria) -> Match | None:
    """Best (face, mirror) pairing for one photo, or None if no usable face."""
    best = None
    for idx, face in enumerate(features.faces):
        if face.face_px < c.min_face_px or face.blur < c.min_sharpness:
            continue
        for mirror in ((False, True) if c.allow_mirror else (False,)):
            s, detail = _score_one(face, features.body, c, mirror)
            if s is None:
                continue
            # tiny preference for un-mirrored results on near ties
            s = s * (0.75 + 0.25 * face.reliability)   # noisy small faces are trusted a little less
            adj = s - (0.01 if mirror else 0.0) - (APPROX_PENALTY if face.approx else 0.0)
            if best is None or adj > best[0]:
                best = (adj, s - (APPROX_PENALTY if face.approx else 0.0), mirror, detail, idx)
    if best is None:
        return None
    return Match(score=best[1], mirrored=best[2], detail=best[3], face_index=best[4])
