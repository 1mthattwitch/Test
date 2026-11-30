import math

import cv2
import numpy as np
import pytest

from posefinder.edit import color, match, pipeline


def gradient(w=400, h=300):
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :].repeat(h, 0)
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None].repeat(w, 1)
    return np.dstack([x, y, ((x.astype(int) + y) // 2).astype(np.uint8)])


def corners_in_source(recipe, W, H, face=None):
    M, (ow, oh), _ = pipeline.build_matrix(recipe, W, H, face)
    inv = np.linalg.inv(M)
    return [(inv @ np.array([x, y, 1.0]))[:2] for x, y in ((0, 0), (ow, 0), (0, oh), (ow, oh))], (ow, oh)


# ---- geometry ---------------------------------------------------------------------------------------------------------
def test_flip_is_exact_mirror():
    src = gradient()
    out = pipeline.render(src, {"flip": True})
    assert out.shape == src.shape and np.array_equal(out, src[:, ::-1])


def test_rotate_positive_is_clockwise_like_the_card_hint():
    src = np.zeros((300, 300, 3), np.uint8); src[:, 145:155] = 255          # vertical bar
    out = pipeline.render(src, {"rotate": 12, "fill": "edge"})
    top = np.nonzero(out[20, :, 0] > 128)[0].mean(); bottom = np.nonzero(out[280, :, 0] > 128)[0].mean()
    assert top > bottom + 10        # clockwise: the top of the bar leans to the right


@pytest.mark.parametrize("deg", [3, 12, 30, -25, 45])
def test_crop_fill_never_shows_empty_corners(deg):
    pts, (ow, oh) = corners_in_source({"rotate": deg}, 400, 300)
    assert (ow, oh) == (400, 300)
    assert all(-1.5 <= x <= 401.5 and -1.5 <= y <= 301.5 for x, y in pts)
    assert pipeline.crop_scale_for_rotation(300, 300, 45) == pytest.approx(math.sqrt(2), rel=1e-6)
    assert pipeline.crop_scale_for_rotation(400, 300, 0) == 1.0


def test_aspect_zoom_and_pan():
    src = gradient()
    sq = pipeline.render(src, {"crop": {"aspect": "1:1"}})
    assert sq.shape[:2] == (300, 300)
    z = pipeline.render(src, {"crop": {"aspect": "1:1", "zoom": 2, "cx": 0, "cy": 0}})
    assert z.shape[:2] == (150, 150) and np.array_equal(z[0, 0], src[0, 0])         # top-left corner kept
    r = pipeline.render(src, {"crop": {"aspect": "1:1", "zoom": 2, "cx": 1, "cy": 1}})
    assert np.array_equal(r[-1, -1], src[-1, -1])
    four5 = pipeline.render(src, {"crop": {"aspect": "4:5"}})
    assert abs(four5.shape[1] / four5.shape[0] - 0.8) < 0.01


def test_face_framing_sets_head_height():
    face = {"bbox": [150, 100, 100, 120]}
    M, (ow, oh), info = pipeline.build_matrix({"crop": {"aspect": "1:1", "head_pct": 40}}, 600, 500, face)
    assert info["face_framed"]
    head_h = 120 * math.hypot(M[0, 0], M[1, 0])
    assert head_h / oh == pytest.approx(0.40, abs=0.03)
    cx = (M @ np.array([200, 160, 1.0]))[0]
    assert abs(cx - ow / 2) < 2


def test_output_size_and_upscale_and_preview_cap():
    src = gradient()
    assert max(pipeline.render(src, {"output": {"size": 100}}).shape[:2]) == 100
    assert pipeline.render(src, {"output": {"upscale": 2}}).shape[:2] == (600, 800)
    assert max(pipeline.render(src, {"output": {"upscale": 4}}, max_side=200).shape[:2]) == 200
    assert pipeline.render(src, {}, max_side=2000).shape == src.shape            # never upscales a preview


# ---- colour -----------------------------------------------------------------------------------------------------------
def test_adjust_directions():
    img = gradient()
    mean = lambda a: float(a.mean())
    assert mean(pipeline.color.adjust(img, {"exposure": 1})) > mean(img) > mean(color.adjust(img, {"exposure": -1}))
    assert color.adjust(img, {"contrast": 60}).std() > img.std() > color.adjust(img, {"contrast": -60}).std()
    gray = color.adjust(img, {"saturation": -100}).astype(int)
    assert np.abs(gray[..., 0] - gray[..., 1]).max() <= 1 and np.abs(gray[..., 1] - gray[..., 2]).max() <= 1
    w = color.adjust(img, {"warmth": 60}).astype(float)
    assert (w[..., 0] - w[..., 2]).mean() > (img[..., 0].astype(float) - img[..., 2]).mean() + 10
    dark = np.full((50, 50, 3), 40, np.uint8); bright = np.full((50, 50, 3), 215, np.uint8)
    assert color.adjust(dark, {"shadows": 80}).mean() > 40 + 5 and abs(color.adjust(bright, {"shadows": 80}).mean() - 215) < 4
    mid = np.full((50, 50, 3), 190, np.uint8)
    assert color.adjust(mid, {"highlights": -80}).mean() < 190 - 5 < 190 + 5 < color.adjust(mid, {"highlights": 80}).mean()   # negative = recover
    assert abs(color.adjust(dark, {"highlights": -80}).mean() - 40) < 3
    edge = np.zeros((60, 60, 3), np.uint8); edge[:, 30:] = 200
    lap = lambda a: cv2.Laplacian(a.astype(np.float32), cv2.CV_32F).var()
    sharp = color.adjust(edge, {"sharpen": 80})
    assert lap(sharp) > lap(edge) * 1.2 and sharp.max() > 200 and sharp.min() == 0
    assert color.adjust(img, {}) is img and color.adjust(img, {"exposure": 0}) is img     # no-op returns the same array


def test_colour_transfer_moves_stats_toward_reference():
    rng = np.random.default_rng(0)
    src = np.clip(rng.normal(90, 25, (80, 80, 3)) + [30, 0, -20], 0, 255).astype(np.uint8)
    ref = np.clip(rng.normal(170, 40, (80, 80, 3)) + [-20, 10, 25], 0, 255).astype(np.uint8)
    ss, rs = color.region_stats(src), color.region_stats(ref)
    full = color.transfer(src, ss, rs, 1.0)
    d = lambda a: np.abs(color.region_stats(a)[0] - rs[0]).sum()
    half = color.transfer(src, ss, rs, 0.5)
    assert d(full) < 0.2 * d(src) and d(src) > d(half) > d(full)
    assert color.transfer(src, ss, rs, 0.0) is src
    # a region-limited measurement ignores the rest of the frame
    framed = np.concatenate([src, np.zeros_like(src)], 1)
    box_stats = color.region_stats(framed, (0, 0, 80, 80))
    assert np.allclose(box_stats[0], ss[0], atol=1e-3)


# ---- alignment --------------------------------------------------------------------------------------------------------
def test_similarity_maps_eyes_exactly():
    src = [(100, 120), (180, 110)]; dst = [(300, 200), (420, 230)]
    M = match.similarity_from_pairs(src, dst)
    assert np.allclose(match.apply(M, src), dst, atol=1e-6)
    s = math.hypot(M[0, 0], M[1, 0])
    assert s == pytest.approx(math.hypot(120, 30) / math.hypot(80, -10))
    with pytest.raises(ValueError):
        match.similarity_from_pairs([(1, 1), (1, 1)], dst)


def test_align_with_mirror_lands_eyes_on_reference():
    W = 640
    src_eyes = [(200.0, 220.0), (300.0, 230.0)]              # as detected (image-left eye first)
    ref_eyes = [(400.0, 300.0), (520.0, 300.0)]
    M = match.align_to_reference(src_eyes, (W, 480), ref_eyes, mirrored=True)
    flipped = sorted([(W - 1 - x, y) for x, y in src_eyes])
    got = sorted(match.apply(M, src_eyes), key=lambda p: p[0])
    assert np.allclose(got, ref_eyes, atol=1e-6)
    assert M[0, 0] * match.flip_matrix(W)[0, 0] > -1e9        # sanity: matrix is finite
    # without mirroring the same call must also work and differ
    M2 = match.align_to_reference(src_eyes, (W, 480), ref_eyes, mirrored=False)
    assert np.allclose(sorted(match.apply(M2, src_eyes)), ref_eyes, atol=1e-6) and not np.allclose(M, M2)


def test_nudge_is_identity_by_default_and_moves():
    assert np.allclose(match.nudge_matrix((200, 100)), np.eye(3))
    M = match.nudge_matrix((200, 100), dx=0.1, dy=-0.2)
    assert np.allclose((M @ [0, 0, 1])[:2], [20, -20])
    S = match.nudge_matrix((200, 100), scale=2)
    assert np.allclose((S @ [100, 50, 1])[:2], [100, 50]) and np.allclose((S @ [101, 50, 1])[:2], [102, 50])


def test_render_with_align_uses_reference_canvas_and_nudge():
    src = gradient(200, 100)
    M = np.eye(3)
    r = {"align": {"M": M.tolist(), "canvas": [300, 150]}}
    out = pipeline.render(src, r)
    assert out.shape[:2] == (150, 300)
    moved = pipeline.render(src, {**r, "nudge": {"dx": 0.1}})
    assert not np.array_equal(out, moved)


# ---- avatar + saving --------------------------------------------------------------------------------------------------
def test_avatar_circle_and_saving(tmp_path):
    out = pipeline.render(gradient(), {"avatar": "circle", "crop": {"aspect": "1:1"}})
    h, w, c = out.shape
    assert c == 4 and h == w == 300 and out[0, 0, 3] == 0 and out[150, 150, 3] == 255
    pipeline.save(out, str(tmp_path / "a.png"), "png")
    pipeline.save(out, str(tmp_path / "a.jpg"), "jpg", 90)
    pipeline.save(out, str(tmp_path / "a.webp"), "webp", 90)
    from PIL import Image
    assert Image.open(tmp_path / "a.png").mode == "RGBA" and Image.open(tmp_path / "a.jpg").mode == "RGB"
    assert Image.open(tmp_path / "a.jpg").getpixel((0, 0)) == (255, 255, 255)        # transparent corners become white in JPEG


def test_blur_fill_and_downscale_do_not_crash():
    src = gradient(800, 600)
    out = pipeline.render(src, {"align": {"M": [[0.3, 0, 100], [0, 0.3, 80], [0, 0, 1]], "canvas": [500, 400]}, "fill": "blur"})
    assert out.shape[:2] == (400, 500) and out.dtype == np.uint8
    tiny = pipeline.render(np.random.default_rng(1).integers(0, 255, (3000, 4000, 3), dtype=np.uint8), {"output": {"size": 200}})
    assert max(tiny.shape[:2]) == 200
