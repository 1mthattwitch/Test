import httpx

from posefinder.sources import fetcher
from posefinder.sources.google_cse import GoogleCSE


def test_google_requires_key():
    ok, why = GoogleCSE().available()
    assert not ok and "config.toml" in why


def test_google_parses(monkeypatch):
    class R:
        def raise_for_status(self): pass
        def json(self): return {"items": [{"link": "http://x/a.jpg", "title": "t", "image": {"thumbnailLink": "http://x/t.jpg"}}]}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: R())
    out = GoogleCSE("k", "cx").search("q", 5)
    assert out[0].url == "http://x/a.jpg" and out[0].source == "google"


def test_fetch_rejects_non_image_and_caches(monkeypatch, tmp_path):
    monkeypatch.setattr(fetcher, "CACHE", tmp_path)
    def handler(req):
        if req.url.path == "/img.png":
            return httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
        return httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetcher.fetch("http://h/page", client) is None
    p = fetcher.fetch("http://h/img.png", client)
    assert p and p.endswith(".png")
    assert fetcher.fetch("http://h/img.png", None) == p  # served from cache, no network
