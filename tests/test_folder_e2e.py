"""Folder indexing + search through the real HTTP API with real models.
Needs a directory of real face photos: set POSEFINDER_SAMPLES (default: the dev scratch dir)."""
import glob
import io
import os
import shutil
import time

import numpy as np
import pytest
from PIL import Image

from posefinder.paths import MODELS

SAMPLES = os.environ.get("POSEFINDER_SAMPLES") or (glob.glob("/tmp/claude-0/*/*/scratchpad/real") or [""])[0]
need = pytest.mark.skipif(not SAMPLES or not os.path.exists(os.path.join(SAMPLES, "obama2.jpg"))
                          or not (MODELS / "face_landmarker.task").exists(), reason="no sample photos/models")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from posefinder import app as appmod
    from posefinder.index.store import Store

    store = Store(tmp_path / "i.sqlite")
    monkeypatch.setattr(appmod, "store", store)
    appmod.scanner.store = store
    appmod.scanner.job = None
    return appmod, TestClient(appmod.app), store


def wait(c, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        p = c.get("/api/index/progress").json()
        if not p["running"]:
            return p
        time.sleep(0.2)
    raise AssertionError("indexing timed out")


def build_library(root):
    root.mkdir()
    sub = root / "nested" / "deeper"
    sub.mkdir(parents=True)
    for n in ("obama.jpg", "obama2.jpg", "lena.jpg", "biden.jpg", "alex-lacamoire.png", "two_people.jpg", "t1.jpg"):
        shutil.copy(os.path.join(SAMPLES, n), sub / n if n.startswith(("biden", "alex")) else root / n)
    (root / "corrupt.jpg").write_bytes(b"\xff\xd8\xff not really a jpeg")
    (root / "notes.txt").write_text("not an image")
    Image.fromarray(np.zeros((200, 200, 3), np.uint8)).save(root / "blank.png")
    rgba = Image.open(os.path.join(SAMPLES, "obama.jpg")).convert("RGBA")
    rgba.putalpha(200)
    rgba.save(root / "rgba.png")
    big = Image.open(os.path.join(SAMPLES, "obama2.jpg")).convert("RGB")
    big = big.resize((big.width * 6, big.height * 6))
    big.save(root / "huge.jpg", quality=70)
    # EXIF-rotated: pixels stored sideways, Orientation=6 says "rotate 90 cw to view"
    side = Image.open(os.path.join(SAMPLES, "obama.jpg")).convert("RGB").rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    side.save(root / "exif_rotated.jpg", exif=exif)


@need
def test_mixed_library_index_search_cache(env, tmp_path):
    appmod, c, store = env
    lib = tmp_path / "my_pics"      # underscore in the name on purpose
    build_library(lib)
    sibling = tmp_path / "my_pics2"  # must not leak into results for my_pics
    sibling.mkdir()
    shutil.copy(os.path.join(SAMPLES, "obama.jpg"), sibling / "sibling.jpg")
    c.post("/api/index", json={"folders": [str(sibling)]})
    wait(c)

    r = c.post("/api/index", json={"folders": [str(lib)]})
    assert r.status_code == 200
    p = wait(c)
    assert p["error"] is None and p["done"] == p["total"] == 12  # txt ignored; corrupt counted

    # cached: a second run must not re-analyse anything
    calls = []
    orig = appmod.get_detector
    from posefinder.index import scanner as sc
    monkey_calls = sc.get_detector
    sc.get_detector = lambda: (calls.append(1), monkey_calls())[1]
    try:
        c.post("/api/index", json={"folders": [str(lib)]})
        wait(c)
        assert calls == []
        # modifying a file invalidates only that file
        time.sleep(0.05)
        shutil.copy(os.path.join(SAMPLES, "obama2.jpg"), lib / "obama.jpg")
        c.post("/api/index", json={"folders": [str(lib)]})
        wait(c)
        assert len(calls) == 1
    finally:
        sc.get_detector = monkey_calls

    crit = dict(yaw=-14, pitch=-4, roll=7, allow_mirror=False)
    body = c.post("/api/search", json={"criteria": crit, "folders": [str(lib)]}).json()
    names = [os.path.basename(x["path"]) for x in body["results"]]
    assert "sibling.jpg" not in names
    assert not any(n in names for n in ("corrupt.jpg", "blank.png", "notes.txt"))
    assert "exif_rotated.jpg" in names and "rgba.png" in names and "huge.jpg" in names
    assert names[0] in ("obama2.jpg", "obama.jpg", "huge.jpg")  # all three are the same -14 deg face
    exif = next(x for x in body["results"] if x["path"].endswith("exif_rotated.jpg"))
    assert abs(exif["roll"]) < 8  # EXIF orientation honoured: otherwise roll would be ~90
    group = [x for x in body["results"] if x["path"].endswith("t1.jpg")]
    assert group, "faces in group photo should be found by the tiled fallback"
    assert body["notes"] == []

    # unindexed files are reported, not silently ignored
    shutil.copy(os.path.join(SAMPLES, "biden.jpg"), lib / "new.jpg")
    notes = c.post("/api/search", json={"criteria": crit, "folders": [str(lib)]}).json()["notes"]
    assert any("not indexed" in n for n in notes)

    # path guard
    inside = c.get("/api/thumb", params={"path": str(lib / "lena.jpg")})
    assert inside.status_code == 200 and inside.headers["content-type"] == "image/jpeg"
    assert c.get("/api/image", params={"path": str(tmp_path / ".." / "etc" / "passwd")}).status_code == 403
    assert c.get("/api/image", params={"path": str(lib / ".." / "my_pics2" / "sibling.jpg")}).status_code == 200  # indexed earlier
    other = tmp_path / "secret"
    other.mkdir()
    (other / "x.jpg").write_bytes(b"x")
    assert c.get("/api/image", params={"path": str(other / "x.jpg")}).status_code == 403

    ex = c.post("/api/export", json={"paths": [str(lib / "lena.jpg")]}).json()
    assert os.path.exists(ex["exported"][0])
    os.remove(ex["exported"][0])


@need
def test_ranking_prefers_nearest_angle_and_flags_mirror(env, tmp_path):
    appmod, c, store = env
    lib = tmp_path / "rank"
    lib.mkdir()
    for n in ("obama.jpg", "obama2.jpg", "lena.jpg", "biden.jpg"):
        shutil.copy(os.path.join(SAMPLES, n), lib / n)
    # a mirrored copy of lena: only matches a target of yaw -20 when mirrored
    Image.open(os.path.join(SAMPLES, "lena.jpg")).transpose(Image.FLIP_LEFT_RIGHT).save(lib / "lena_flipped.jpg")
    c.post("/api/index", json={"folders": [str(lib)]})
    wait(c)
    with open(os.path.join(SAMPLES, "lena.jpg"), "rb") as fh:   # target = what the UI would read from the reference photo
        ref = c.post("/api/reference", files={"file": ("r.jpg", fh, "image/jpeg")}).json()["features"]["faces"][0]
    tgt = dict(yaw=ref["yaw"], pitch=ref["pitch"], roll=ref["roll"])
    res = c.post("/api/search", json={"criteria": dict(**tgt, allow_mirror=True), "folders": [str(lib)]}).json()["results"]
    names = [os.path.basename(x["path"]) for x in res]
    assert names[0] == "lena.jpg"
    # lena_flipped (yaw ~ -20) matches via mirror and should rank right behind lena
    assert names.index("lena_flipped.jpg") <= 2
    f = next(x for x in res if x["path"].endswith("lena_flipped.jpg"))
    assert f["mirrored"] and f["score"] > 0.8
    res2 = c.post("/api/search", json={"criteria": dict(**tgt, allow_mirror=False), "folders": [str(lib)]}).json()["results"]
    f2 = next(x for x in res2 if x["path"].endswith("lena_flipped.jpg"))
    assert not f2["mirrored"] and f2["score"] < 0.2
    assert ref["yaw"] > 22      # regression: yaw used to be under-reported (~20) because of MediaPipe's compressed matrix yaw
    assert abs(f["yaw"] + ref["yaw"]) < 6


@need
def test_cancel_index(env, tmp_path):
    appmod, c, store = env
    lib = tmp_path / "many"
    lib.mkdir()
    for i in range(30):
        shutil.copy(os.path.join(SAMPLES, "biden.jpg"), lib / f"b{i}.jpg")
    c.post("/api/index", json={"folders": [str(lib)]})
    time.sleep(0.5)
    c.post("/api/index/cancel", json={})
    p = wait(c)
    assert not p["running"] and p["done"] < 30
