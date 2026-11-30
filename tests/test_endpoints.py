import json
import os
import stat
import subprocess
import sys
import textwrap
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from posefinder import app as appmod
from posefinder.analysis import localmodels as lm
from posefinder.analysis.features import Face, PhotoFeatures
from posefinder.index.store import Store

FAKE_LLAMA = textwrap.dedent('''\
    #!%s
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    port = int(sys.argv[sys.argv.index("--port") + 1])
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            ok = self.path in ("/health", "/v1/models")
            self.send_response(200 if ok else 404); self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "local"}]}).encode())
        def do_POST(self):
            n = int(self.headers["content-length"]); body = json.loads(self.rfile.read(n))
            has_img = "image_url" in json.dumps(body)
            text = '{"facing":"left","gaze":"x","caption":"fake gguf","match_score": %%d}' %% (8 if has_img else 0)
            out = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self.send_response(200); self.send_header("content-length", str(len(out))); self.end_headers(); self.wfile.write(out)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
''' % sys.executable)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "CACHE_FILE", tmp_path / "lm.json")
    monkeypatch.setattr(appmod, "store", Store(tmp_path / "i.sqlite"))
    lm._state["scanning"] = False
    return TestClient(appmod.app)


def test_scan_endpoint_and_listing(client, tmp_path):
    root = tmp_path / "L"
    (root / "g").mkdir(parents=True)
    (root / "g" / "m.gguf").write_bytes(b"x"); (root / "g" / "mmproj-m.gguf").write_bytes(b"x")
    assert client.post("/api/local-models/scan", json={"roots": [str(root)]}).json()["started"]
    for _ in range(100):
        d = client.get("/api/local-models").json()
        if not d["scanning"] and d["finished"]:
            break
        time.sleep(0.05)
    assert [m["name"] for m in d["models"]] == ["m"] and d["models"][0]["vision"]
    assert client.post("/api/local-models/scan", json={"roots": []}).status_code in (200, 400)


def test_pick_folder_and_open_guard(client, tmp_path, monkeypatch):
    class R: returncode = 0; stdout = "/some/dir\n"
    monkeypatch.setattr(appmod.subprocess, "run", lambda *a, **k: R())
    assert client.post("/api/pick-folder").json()["folder"] == os.sep.join(["", "some", "dir"])
    R.returncode = 1
    assert client.post("/api/pick-folder").status_code == 501
    opened = []
    monkeypatch.setattr(appmod.subprocess, "Popen", lambda cmd, **k: opened.append(cmd))
    img = tmp_path / "ok" / "a.jpg"
    img.parent.mkdir()
    Image.new("RGB", (8, 8)).save(img)
    appmod.allowed_roots.add(str(img.parent.resolve()))
    assert client.post("/api/open", json={"path": str(img)}).status_code == 200 and opened
    assert client.post("/api/open", json={"path": "/etc/passwd"}).status_code == 403


def test_gguf_model_served_on_demand_and_used_for_rerank(client, tmp_path, monkeypatch):
    exe = tmp_path / "llama-server"
    exe.write_text(FAKE_LLAMA); exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setitem(appmod.cfg["models"], "llama_server", str(exe))
    appmod.llama.port = 18091
    try:
        r = client.post("/api/vlm/prepare", json={"vlm": {"source": "gguf", "gguf": "m.gguf", "mmproj": "p.gguf"}}).json()
        assert r["ok"], r
        folder = tmp_path / "f"; folder.mkdir()
        st = appmod.store
        for i, yaw in enumerate((0, 10)):
            p = folder / f"{i}.jpg"; Image.new("RGB", (300, 300)).save(p)
            s = p.stat()
            st.put(str(p.resolve()), s.st_mtime, s.st_size, PhotoFeatures(300, 300, [Face(yaw, 0, 0, yaw, 0, [0, 0, 200, 200], 200, 50)]))
        body = {"criteria": dict(yaw=0, pitch=0, roll=0, allow_mirror=False), "folders": [str(folder)],
                "vlm": {"enabled": True, "source": "gguf", "gguf": "m.gguf", "mmproj": "p.gguf", "target": "x", "weight": 1.0, "top_n": 5}}
        res = client.post("/api/search", json=body).json()
        assert res["notes"] == [] and all(x["vlm"]["caption"] == "fake gguf" for x in res["results"])
        assert abs(res["results"][0]["score"] - 0.8) < 1e-9     # weight 1.0 => AI score only (8/10)
    finally:
        appmod.llama.stop()


def test_missing_llama_server_is_explained(client, monkeypatch):
    monkeypatch.setitem(appmod.cfg["models"], "llama_server", "")
    r = client.post("/api/vlm/prepare", json={"vlm": {"source": "gguf", "gguf": "m.gguf"}}).json()
    assert not r["ok"] and "llama-server" in r["note"]
