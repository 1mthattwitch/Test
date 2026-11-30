"""Photo studio through the HTTP API with real photos and real face detection."""
import glob
import io
import os
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from posefinder.paths import MODELS

SAMPLES = os.environ.get("POSEFINDER_SAMPLES") or (glob.glob("/tmp/claude-0/*/*/scratchpad/real") or [""])[0]
need = pytest.mark.skipif(not SAMPLES or not os.path.exists(os.path.join(SAMPLES, "lena.jpg"))
                          or not (MODELS / "face_landmarker.task").exists(), reason="no sample photos/models")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from posefinder import app as appmod
    from posefinder.index.store import Store
    monkeypatch.setattr(appmod, "store", Store(tmp_path / "i.sqlite"))
    monkeypatch.setattr(appmod, "EXPORTS", tmp_path / "exports")
    (tmp_path / "exports").mkdir()
    appmod._rgb_cache.clear(); appmod.reference.clear()
    pics = tmp_path / "pics"; pics.mkdir()
    for n in ("lena.jpg", "obama2.jpg", "alex-lacamoire.png", "obama-1080p.jpg", "messi5.jpg"):
        shutil.copy(os.path.join(SAMPLES, n), pics / n)
    for root in (pics, tmp_path / "exports"):
        appmod.allowed_roots.add(str(root.resolve()))
    return appmod, TestClient(appmod.app), pics, tmp_path


def upload_ref(c, path):
    with open(path, "rb") as f:
        return c.post("/api/reference", files={"file": ("r.jpg", f, "image/jpeg")}).json()["features"]


def eyes_of(appmod, rgb):
    f = appmod.get_detector().analyze(rgb).faces
    return None if not f else sorted(f[0].eyes, key=lambda e: e[0])


@need
def test_open_preview_and_recipe_persistence(env):
    appmod, c, pics, tmp = env
    p = str(pics / "obama2.jpg")
    o = c.post("/api/studio/open", json={"path": p}).json()
    assert o["width"] > 0 and o["face"]["eyes"] and not o["has_reference"] and o["recipe"] == {}
    r = c.post("/api/studio/preview", json={"path": p, "recipe": {"flip": True, "crop": {"aspect": "1:1"}}, "max_side": 300})
    im = Image.open(io.BytesIO(r.content))
    assert r.headers["content-type"] == "image/jpeg" and im.size[0] == im.size[1] and max(im.size) <= 300
    rc = c.post("/api/studio/preview", json={"path": p, "recipe": {"avatar": "circle", "crop": {"aspect": "1:1"}}})
    assert rc.headers["content-type"] == "image/png" and Image.open(io.BytesIO(rc.content)).mode == "RGBA"
    c.post("/api/studio/recipe", json={"path": p, "recipe": {"rotate": 5}})
    assert c.get("/api/studio/recipe", params={"path": p}).json()["recipe"] == {"rotate": 5}
    assert c.post("/api/studio/open", json={"path": p}).json()["recipe"] == {"rotate": 5}
    c.delete("/api/studio/recipe", params={"path": p})
    assert c.get("/api/studio/recipe", params={"path": p}).json()["recipe"] == {}


@need
def test_automatch_lands_eyes_on_reference_eyes(env):
    appmod, c, pics, tmp = env
    ref = upload_ref(c, os.path.join(SAMPLES, "lena.jpg"))
    ref_eyes = sorted(ref["faces"][0]["eyes"], key=lambda e: e[0])
    p = str(pics / "obama2.jpg")
    am = c.post("/api/studio/automatch", json={"path": p, "mirrored": False, "color_strength": 0.0}).json()
    assert am["recipe"]["align"]["canvas"] == [ref["width"], ref["height"]]
    exp = c.post("/api/studio/export", json={"path": p, "recipe": {**am["recipe"], "output": {"format": "png"}}}).json()
    assert (exp["width"], exp["height"]) == (ref["width"], ref["height"])
    out = np.asarray(Image.open(exp["path"]).convert("RGB"))
    got = eyes_of(appmod, out)
    assert got is not None, "face must still be detectable after the alignment"
    err = max(np.hypot(g[0] - r[0], g[1] - r[1]) for g, r in zip(got, ref_eyes))
    eye_dist = np.hypot(*(np.array(ref_eyes[1]) - np.array(ref_eyes[0])))
    assert err < 0.12 * eye_dist, f"eyes off by {err:.1f}px (eye distance {eye_dist:.0f}px)"


@need
def test_automatch_mirrored_photo_and_colour_transfer(env):
    appmod, c, pics, tmp = env
    ref = upload_ref(c, os.path.join(SAMPLES, "lena.jpg"))
    ref_eyes = sorted(ref["faces"][0]["eyes"], key=lambda e: e[0])
    p = str(pics / "alex-lacamoire.png")
    am = c.post("/api/studio/automatch", json={"path": p, "mirrored": True, "color_strength": 1.0}).json()
    assert am["recipe"]["color_match"]["strength"] == 1.0 and am["mirrored"]
    plain = {k: v for k, v in am["recipe"].items() if k != "color_match"}
    a = np.asarray(Image.open(io.BytesIO(c.post("/api/studio/preview", json={"path": p, "recipe": plain, "max_side": 512}).content)))
    b = np.asarray(Image.open(io.BytesIO(c.post("/api/studio/preview", json={"path": p, "recipe": am["recipe"], "max_side": 512}).content)))
    ref_rgb = np.asarray(Image.open(os.path.join(SAMPLES, "lena.jpg")).convert("RGB"))
    from posefinder.edit import color
    ref_mean = color.region_stats(ref_rgb)[0]
    box = ref["faces"][0]["bbox"]
    rs = color.region_stats(ref_rgb, box)[0]
    sa, sb = color.region_stats(a, box)[0], color.region_stats(b, box)[0]
    assert np.abs(sb - rs).sum() < 0.6 * np.abs(sa - rs).sum(), "colour transfer should pull the face colours toward the reference"
    exp = c.post("/api/studio/export", json={"path": p, "recipe": {**plain, "output": {"format": "png"}}}).json()
    got = eyes_of(appmod, np.asarray(Image.open(exp["path"]).convert("RGB")))
    assert got is not None
    eye_dist = np.hypot(*(np.array(ref_eyes[1]) - np.array(ref_eyes[0])))
    assert max(np.hypot(g[0] - r[0], g[1] - r[1]) for g, r in zip(got, ref_eyes)) < 0.15 * eye_dist


@need
def test_export_names_formats_and_guards(env):
    appmod, c, pics, tmp = env
    p = str(pics / "obama-1080p.jpg")
    r1 = c.post("/api/studio/export", json={"path": p, "recipe": {"crop": {"aspect": "1:1", "head_pct": 45}, "output": {"size": 1080, "format": "jpg", "quality": 90}}}).json()
    r2 = c.post("/api/studio/export", json={"path": p, "recipe": {"output": {"size": 500, "format": "webp"}}}).json()
    r3 = c.post("/api/studio/export", json={"path": p, "recipe": {"output": {"size": 500, "format": "jpg"}}}).json()
    assert r1["path"].endswith("obama-1080p_adjusted.jpg") and (r1["width"], r1["height"]) == (1080, 1080)
    assert r2["path"].endswith(".webp") and r3["path"].endswith("obama-1080p_adjusted_2.jpg")
    assert os.path.exists(os.path.join(SAMPLES, "obama-1080p.jpg")) and os.path.getsize(p) == os.path.getsize(os.path.join(SAMPLES, "obama-1080p.jpg"))   # original untouched
    assert c.post("/api/studio/export", json={"path": p, "recipe": {"output": {"format": "bmp"}}}).status_code == 400
    assert c.post("/api/studio/export", json={"path": p, "recipe": {"output": {"upscale": 4, "size": 40000}}}).status_code == 400
    assert c.post("/api/studio/preview", json={"path": "/etc/passwd", "recipe": {}}).status_code == 403
    assert c.post("/api/studio/automatch", json={"path": "/etc/passwd"}).status_code == 403
    assert c.post("/api/studio/export", json={"path": p, "recipe": {"crop": "not-a-dict"}}).status_code == 400


@need
def test_automatch_errors_are_explained(env):
    appmod, c, pics, tmp = env
    p = str(pics / "obama2.jpg")
    r = c.post("/api/studio/automatch", json={"path": p})
    assert r.status_code == 409 and "reference" in r.json()["detail"].lower()
    upload_ref(c, os.path.join(SAMPLES, "lena.jpg"))
    blank = pics / "blank.png"; Image.new("RGB", (300, 300), (90, 90, 90)).save(blank)
    r = c.post("/api/studio/automatch", json={"path": str(blank)})
    assert r.status_code == 409 and "eyes" in r.json()["detail"].lower()
