"""Signed-angle checks: yaw>0 = turned toward image right, pitch>0 = looking up. Absolute values alone hid sign bugs."""
import glob
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from posefinder.analysis.geometry import NOSE_FORWARD_RATIO, yaw_from_landmarks
from posefinder.paths import MODELS

SAMPLES = os.environ.get("POSEFINDER_SAMPLES") or (glob.glob("/tmp/claude-0/*/*/scratchpad/real") or [""])[0]
need = pytest.mark.skipif(not SAMPLES or not os.path.exists(os.path.join(SAMPLES, "obama-1080p.jpg"))
                          or not (MODELS / "face_landmarker.task").exists(), reason="no sample photos/models")


# ---- pure geometry ---------------------------------------------------------------------------------------------
def head(theta_deg, roll_deg=0.0, span=100.0):
    """2D landmarks of an idealised head turned by theta toward image right and tilted by roll (clockwise)."""
    t, r = math.radians(theta_deg), math.radians(roll_deg)
    w = span / math.cos(t)                       # true eye-corner span W such that projected span = span
    a, b = np.array([-span / 2, 0.0]), np.array([span / 2, 0.0])
    nose = np.array([NOSE_FORWARD_RATIO * w * math.sin(t), 0.5 * span])
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])   # image coords, y down
    return R @ nose, R @ a, R @ b


@pytest.mark.parametrize("theta", [-60, -40, -20, -5, 0, 5, 20, 40, 60])
def test_yaw_recovers_known_turn_and_sign(theta):
    nose, a, b = head(theta)
    assert yaw_from_landmarks(nose, a, b) == pytest.approx(theta, abs=1e-6)


@pytest.mark.parametrize("roll", [-30, -10, 15, 40])
def test_yaw_unaffected_by_head_tilt(roll):
    nose, a, b = head(25, roll_deg=roll)
    assert yaw_from_landmarks(nose, a, b) == pytest.approx(25, abs=1e-6)


def test_yaw_mirror_antisymmetry_and_degenerate():
    n, a, b = head(30)
    assert yaw_from_landmarks(n * [-1, 1], b * [-1, 1], a * [-1, 1]) == pytest.approx(-30, abs=1e-6)
    assert yaw_from_landmarks((0, 0), (5, 5), (5, 5)) == 0.0


# ---- real photos + synthetic rotation rig ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def det():
    from posefinder.analysis.detector import get_detector
    return get_detector()


def _lm(det, rgb):
    import mediapipe as mp
    r = det.face.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return r.face_landmarks[0]


@need
@pytest.mark.parametrize("applied", [-20, 20, 30])
def test_rig_yaw_sign_and_monotonic(det, applied):
    from posefinder.analysis.detector import load_image
    from synth_rig import render
    rgb = load_image(os.path.join(SAMPLES, "obama-1080p.jpg"))
    lm = _lm(det, rgb)
    base = det.analyze(rgb).faces[0].yaw
    got = det.analyze(render(rgb, lm, applied, 0)).faces[0].yaw - base
    assert math.copysign(1, got) == math.copysign(1, applied) and abs(got) > 4


@need
@pytest.mark.parametrize("applied", [-20, 20])
def test_rig_pitch_sign(det, applied):
    from posefinder.analysis.detector import load_image
    from synth_rig import render
    rgb = load_image(os.path.join(SAMPLES, "obama-1080p.jpg"))
    lm = _lm(det, rgb)
    base = det.analyze(rgb).faces[0].pitch
    got = det.analyze(render(rgb, lm, 0, applied)).faces[0].pitch - base
    assert math.copysign(1, got) == math.copysign(1, applied) and abs(got) > 8   # +20 (nose up) must read as looking UP


@need
def test_yaw_not_compressed_like_mediapipe_matrix(det):
    from posefinder.analysis.detector import load_image
    f = det.analyze(load_image(os.path.join(SAMPLES, "lena.jpg"))).faces[0]
    assert f.yaw > 25 and f.yaw > 1.3 * f.yaw_matrix > 0


@need
def test_frontal_reads_frontal(det):
    from posefinder.analysis.detector import load_image
    for n in ("obama.jpg", "obama-1080p.jpg", "obama-720p.jpg"):
        f = det.analyze(load_image(os.path.join(SAMPLES, n))).faces[0]
        assert abs(f.yaw) < 3 and abs(f.roll) < 3
