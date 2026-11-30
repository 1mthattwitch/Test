import math

import numpy as np

from posefinder.analysis.features import Body, Face, PhotoFeatures
from posefinder.analysis.geometry import angle_diff, euler_from_matrix
from posefinder.analysis.vlm import parse_judgement
from posefinder.index.store import Store
from posefinder.matching.rerank import blend
from posefinder.matching.scorer import Criteria, best_match


def rot_y(deg):
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    return m


def rot_x(deg):
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    return m


def rot_z(deg):
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    return m


def test_euler_identity_and_axes():
    assert euler_from_matrix(np.eye(4)) == (0, 0, 0) or all(abs(v) < 1e-6 for v in euler_from_matrix(np.eye(4)))
    y, p, r = euler_from_matrix(rot_y(25))
    assert abs(abs(y) - 25) < 1e-6 and abs(p) < 1e-6 and abs(r) < 1e-6
    # opposite rotation gives opposite sign
    assert abs(euler_from_matrix(rot_y(-25))[0] + y) < 1e-6
    y, p, r = euler_from_matrix(rot_x(15))
    assert abs(abs(p) - 15) < 1e-6 and abs(y) < 1e-6
    y, p, r = euler_from_matrix(rot_z(10))
    assert abs(abs(r) - 10) < 1e-6


def test_euler_ignores_scale():
    m = rot_y(20)
    m[:3, :3] *= 7.5
    assert abs(abs(euler_from_matrix(m)[0]) - 20) < 1e-6


def face(yaw=0, pitch=0, roll=0, px=300, blur=100, gaze=None):
    return Face(yaw, pitch, roll, yaw if gaze is None else gaze, pitch, [0, 0, px, px], px, blur)


def feats(*faces, body=None):
    return PhotoFeatures(1000, 1000, list(faces), body)


def test_angle_diff_wraps():
    assert angle_diff(179, -179) == 2


def test_ranking_by_yaw():
    c = Criteria(yaw=20, pitch=0, roll=0, allow_mirror=False)
    near, mid, far = (best_match(feats(face(y)), c) for y in (18, 35, 70))
    assert near.score > mid.score > far.score
    assert near.score > 0.97 and 0.1 < far.score < 0.3     # 50 degrees off with a 25 degree tolerance => 0.2


def test_mirror_match_flagged():
    c = Criteria(yaw=30, pitch=0, roll=0, allow_mirror=True)
    m = best_match(feats(face(-30)), c)
    assert m.mirrored and m.score > 0.95
    assert best_match(feats(face(-30)), Criteria(yaw=30, pitch=0, roll=0, allow_mirror=False)).score < 0.2


def test_unmirrored_preferred_on_tie():
    m = best_match(feats(face(0)), Criteria(yaw=0, pitch=0, roll=0))
    assert not m.mirrored


def test_quality_gates_and_multi_face():
    c = Criteria(yaw=0, pitch=0, roll=0, min_face_px=200, allow_mirror=False)
    assert best_match(feats(face(0, px=100)), c) is None
    m = best_match(feats(face(60, px=300), face(2, px=250)), c)  # picks the better face
    assert m.score > 0.9
    assert best_match(feats(), c) is None


def test_gaze_and_body_weights():
    c = Criteria(yaw=0, pitch=0, roll=0, gaze_yaw=0, gaze_pitch=0, w_head=0, w_gaze=1, allow_mirror=False)
    on = best_match(feats(face(40, gaze=0)), c)
    off = best_match(feats(face(0, gaze=40)), c)
    assert on.score > off.score
    cb = Criteria(body_yaw=30, body_roll=0, w_head=0, w_body=1, allow_mirror=False)
    assert best_match(feats(face(), body=Body(30, 0, 1)), cb).score > best_match(feats(face(), body=Body(-30, 0, 1)), cb).score
    assert best_match(feats(face()), cb) is None  # no body detected


def test_store_cache_invalidation(tmp_path):
    s = Store(tmp_path / "t.sqlite")
    f = feats(face(10))
    s.put("/a/b.jpg", 1.0, 100, f)
    assert s.get("/a/b.jpg", 1.0, 100).faces[0].yaw == 10
    assert s.get("/a/b.jpg", 2.0, 100) is None  # modified
    assert s.get("/a/b.jpg", 1.0, 101) is None
    assert [p for p, _ in s.under("/a")] == ["/a/b.jpg"]
    s.put_caption("/a/b.jpg", "m", "hi")
    assert s.get_caption("/a/b.jpg", "m") == "hi"


def test_vlm_parse_and_blend():
    j = parse_judgement('Sure! {"facing":"left","gaze":"camera","caption":"x","match_score": 8}')
    assert j["match_score"] == 0.8
    assert parse_judgement("no json") is None
    assert parse_judgement('{"match_score": 99}')["match_score"] == 1.0
    assert blend(0.5, None, 0.9) == 0.5
    assert abs(blend(0.2, 1.0, 0.5) - 0.6) < 1e-9


def test_store_under_is_exact_prefix_not_wildcard(tmp_path):
    import os
    s = Store(tmp_path / "t.sqlite")
    f = feats(face(1))
    base = os.sep + "pics"
    for p in (base + os.sep + "a.jpg", base + os.sep + "sub" + os.sep + "b.jpg",
              base + "2" + os.sep + "c.jpg",            # sibling folder sharing the prefix
              os.sep + "pXcs" + os.sep + "d.jpg",       # '_'/'%' must not behave as wildcards
              os.sep + "p_cs" + os.sep + "e.jpg"):
        s.put(p, 1.0, 1, f)
    assert sorted(os.path.basename(p) for p, _ in s.under(base)) == ["a.jpg", "b.jpg"]
    assert [os.path.basename(p) for p, _ in s.under(os.sep + "p_cs")] == ["e.jpg"]
    assert [os.path.basename(p) for p, _ in s.under(os.sep + "p%cs")] == []


def test_match_reports_which_face_matched():
    c = Criteria(yaw=0, pitch=0, roll=0, allow_mirror=False)
    m = best_match(feats(face(60, px=400), face(1, px=250)), c)
    assert m.face_index == 1  # the smaller, better-matching face, not the largest one


def test_coarse_yaw_from_pose():
    from posefinder.analysis.geometry import coarse_yaw_from_pose as cy
    # frontal: nose midway between ears
    assert abs(cy((100, 50, 1), (60, 45, 1), (140, 45, 1))) < 1
    # turned toward image right: nose displaced right of ear midpoint
    assert 25 < cy((120, 50, 1), (60, 45, 1), (140, 45, 1)) < 45
    assert cy((80, 50, 1), (60, 45, 1), (140, 45, 1)) < 0
    # profile: one ear hidden; nose to the right of the visible ear => facing right
    assert cy((130, 50, 1), (100, 45, 1), (140, 45, 0.1)) == 80
    assert cy((70, 50, 1), (100, 45, 1), (140, 45, 0.1)) == -80
    assert cy((70, 50, 0.1), (100, 45, 1), (140, 45, 1)) is None   # nose not visible
    assert cy((70, 50, 1), (100, 45, 0.1), (140, 45, 0.1)) is None  # no ear visible


def test_approx_face_only_scores_yaw_and_ranks_lower():
    c = Criteria(yaw=80, pitch=0, roll=0, allow_mirror=False)
    real = face(80)
    prof = Face(80, 0, 0, 80, 0, [0, 0, 100, 100], 100, 0, approx=True)
    a, b = best_match(feats(real), c), best_match(feats(prof), c)
    assert a.score > 0.99 and abs(b.score - 0.85) < 1e-9
    # pitch/roll of an approximate face are unknown and must not hurt it
    c2 = Criteria(yaw=80, pitch=40, roll=30, allow_mirror=False)
    assert abs(best_match(feats(prof), c2).score - 0.85) < 1e-9
