"""VLM layer against a fake local server (Ollama + OpenAI-compatible dialects). Real model quality is NOT tested here."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from posefinder.analysis.vlm import VLM


class Fake(BaseHTTPRequestHandler):
    requests: list = []
    mode = "ok"

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "fake-vl:7b"}]})
        elif self.path == "/v1/models":
            self._send({"data": [{"id": "fake-openai"}]})
        else:
            self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Fake.requests.append((self.path, body))
        if Fake.mode == "slow":
            time.sleep(2)
        if Fake.mode == "garbage":
            text = "I cannot answer that"
        elif Fake.mode == "http500":
            return self._send({"error": "boom"}, 500)
        else:
            text = 'Here you go: {"facing":"left","gaze":"camera","caption":"looks left","match_score": 9}'
        if self.path == "/api/chat":
            self._send({"message": {"content": text}})
        else:
            self._send({"choices": [{"message": {"content": text}}]})


@pytest.fixture()
def server():
    Fake.requests, Fake.mode = [], "ok"
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture()
def img(tmp_path):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (1600, 1200), (120, 90, 60)).save(p)
    return str(p)


def test_ollama_dialect(server, img):
    v = VLM(server, "fake-vl:7b", "ollama")
    assert v.models() == ["fake-vl:7b"] and v.available()
    j = v.judge(img, "looking over her left shoulder")
    assert j["match_score"] == 0.9 and j["caption"] == "looks left"
    path, body = Fake.requests[-1]
    assert path == "/api/chat" and body["format"] == "json" and body["stream"] is False
    assert "looking over her left shoulder" in body["messages"][0]["content"]
    import base64, io
    sent = Image.open(io.BytesIO(base64.b64decode(body["messages"][0]["images"][0])))
    assert max(sent.size) <= 768  # image downscaled before sending


def test_openai_dialect(server, img):
    v = VLM(server, "fake-openai", "openai")
    assert v.models() == ["fake-openai"]
    assert v.judge(img, "x")["match_score"] == 0.9
    path, body = Fake.requests[-1]
    assert path == "/v1/chat/completions"
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_failures_degrade_gracefully(server, img):
    v = VLM(server, "m", "ollama")
    Fake.mode = "garbage"
    assert v.judge(img, "x") is None
    Fake.mode = "http500"
    assert v.judge(img, "x") is None and v.caption(img) is None
    Fake.mode = "slow"
    assert VLM(server, "m", "ollama", timeout=0.5).judge(img, "x") is None
    assert VLM("http://127.0.0.1:9", "m").models() == [] and not VLM("http://127.0.0.1:9", "m").available()


def test_search_blends_vlm_and_falls_back(server, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from posefinder import app as appmod
    from posefinder.analysis.features import Face, PhotoFeatures
    from posefinder.index.store import Store

    st = Store(tmp_path / "i.sqlite")
    monkeypatch.setattr(appmod, "store", st)
    folder = tmp_path / "f"
    folder.mkdir()
    for i, yaw in enumerate((0, 10, 40)):
        p = folder / f"{i}.jpg"
        Image.new("RGB", (400, 400)).save(p)
        s = p.stat()
        st.put(str(p.resolve()), s.st_mtime, s.st_size,
               PhotoFeatures(400, 400, [Face(yaw, 0, 0, yaw, 0, [0, 0, 300, 300], 300, 100)]))
    monkeypatch.setitem(appmod.cfg["vlm"], "base_url", server)
    c = TestClient(appmod.app)
    base = {"criteria": dict(yaw=0, pitch=0, roll=0, allow_mirror=False), "folders": [str(folder)]}
    plain = c.post("/api/search", json=base).json()
    assert plain["notes"] == [] and [round(r["score"], 2) for r in plain["results"]] == [1.0, 0.86, 0.28]
    withv = c.post("/api/search", json={**base, "vlm": {"enabled": True, "model": "fake-vl:7b", "target": "x", "weight": 0.5, "top_n": 2}}).json()
    top2 = withv["results"][:2]
    assert all("vlm" in r for r in withv["results"][:2]) and "vlm" not in withv["results"][2]
    assert abs(top2[0]["score"] - (0.5 * top2[0]["geo_score"] + 0.5 * 0.9)) < 1e-9
    # server down -> geometry-only ranking plus a note, no crash
    monkeypatch.setitem(appmod.cfg["vlm"], "base_url", "http://127.0.0.1:9")
    down = c.post("/api/search", json={**base, "vlm": {"enabled": True, "model": "m", "target": "x"}}).json()
    assert any("VLM not reachable" in n for n in down["notes"])
    assert [r["path"] for r in down["results"]] == [r["path"] for r in plain["results"]]
