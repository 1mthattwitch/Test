"""End-to-end with real MediaPipe models. Skipped if models or a sample photo are unavailable."""
import glob
import os

import numpy as np
import pytest
from PIL import Image

from posefinder.paths import MODELS

SAMPLES = glob.glob(os.environ.get("POSEFINDER_SAMPLE", "/tmp/claude-0/*/*/scratchpad/faces/lena.jpg"))
pytestmark = pytest.mark.skipif(not SAMPLES or not (MODELS / "face_landmarker.task").exists(), reason="no sample/models")


def test_mirror_symmetry_and_ranking_through_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from posefinder import app as appmod
    from posefinder.index.store import Store

    img = Image.open(SAMPLES[0]).convert("RGB")
    folder = tmp_path / "pics"
    folder.mkdir()
    img.save(folder / "orig.jpg")
    img.transpose(Image.FLIP_LEFT_RIGHT).save(folder / "flipped.jpg")
    Image.fromarray(np.zeros((300, 300, 3), np.uint8)).save(folder / "blank.jpg")
    monkeypatch.setattr(appmod, "store", Store(tmp_path / "i.sqlite"))
    appmod.scanner.store = appmod.store
    c = TestClient(appmod.app)

    with open(folder / "orig.jpg", "rb") as f:
        ref = c.post("/api/reference", files={"file": ("r.jpg", f, "image/jpeg")}).json()["features"]
    a = ref["faces"][0]
    assert c.post("/api/index", json={"folders": [str(folder)]}).status_code == 200
    import time
    for _ in range(100):
        p = c.get("/api/index/progress").json()
        if not p["running"]:
            break
        time.sleep(0.3)
    assert p["done"] == 3

    crit = dict(yaw=a["yaw"], pitch=a["pitch"], roll=a["roll"], allow_mirror=False)
    res = c.post("/api/search", json={"criteria": crit, "folders": [str(folder)]}).json()["results"]
    names = [os.path.basename(r["path"]) for r in res]
    assert names[0] == "orig.jpg" and "blank.jpg" not in names  # blank has no face
    flipped = next(r for r in res if r["path"].endswith("flipped.jpg"))
    assert abs(flipped["yaw"] + a["yaw"]) < 3  # mirroring negates yaw

    res = c.post("/api/search", json={"criteria": {**crit, "allow_mirror": True}, "folders": [str(folder)]}).json()["results"]
    f2 = next(r for r in res if r["path"].endswith("flipped.jpg"))
    assert f2["mirrored"] and f2["score"] > 0.8

    # path traversal guard
    assert c.get("/api/image", params={"path": "/etc/passwd"}).status_code == 403
