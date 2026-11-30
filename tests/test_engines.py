"""Search engines against fixtures / mocked HTTP. NOT verified against the live sites (the build sandbox cannot reach them);
the app's 'Test engines' button does that on the user's own network."""
import glob
import json
import os
import shutil
import time

import pytest
from PIL import Image

from posefinder.sources import brave, collect as collect_mod, dedupe, flickr, http, openverse, registry, wikimedia, yahoo
from posefinder.sources.base import Candidate, ImageSource


class Resp:
    def __init__(self, data=None, text=""):
        self._d, self.text = data, text

    def json(self):
        return self._d


def fake_get(monkeypatch, handler):
    calls = []
    monkeypatch.setattr(http, "get", lambda url, **kw: (calls.append((url, kw)), handler(url, kw))[1])
    return calls


# ---- individual engines ---------------------------------------------------------------------------------------------
def test_wikimedia_parses_licence_and_skips_svg(monkeypatch):
    data = {"query": {"pages": {
        "2": {"index": 2, "title": "File:Svg.svg", "imageinfo": [{"mime": "image/svg+xml", "url": "u"}]},
        "1": {"index": 1, "title": "File:Jane Doe 2019.jpg", "imageinfo": [{
            "mime": "image/jpeg", "url": "https://upload/x.jpg", "thumburl": "https://upload/t/x.jpg", "descriptionurl": "https://commons/File:Jane",
            "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "Artist": {"value": '<a href="u">Some Person</a>'}}}]}}}}
    calls = fake_get(monkeypatch, lambda u, kw: Resp(data))
    out = wikimedia.WikimediaCommons().search("jane doe", 5)
    assert [c.title for c in out] == ["Jane Doe 2019.jpg"]
    c = out[0]
    assert c.license == "CC BY-SA 4.0" and c.creator == "Some Person" and c.page.endswith("File:Jane") and c.url == "https://upload/t/x.jpg"
    assert "PoseFinder" in calls[0][1]["headers"]["User-Agent"] and "jane doe" in calls[0][1]["params"]["gsrsearch"]
    fake_get(monkeypatch, lambda u, kw: Resp({}))      # no 'query' key at all (zero hits)
    assert wikimedia.WikimediaCommons().search("zzz", 5) == []


def test_openverse_paginates_and_formats_licence(monkeypatch):
    pages = {1: [{"url": f"https://i/{i}.jpg", "thumbnail": "t", "title": "T", "creator": "C", "license": "by-sa", "license_version": "4.0",
                  "foreign_landing_url": "https://page"} for i in range(5)], 2: [{"url": "https://i/9.jpg", "license": "cc0"}], 3: []}
    calls = fake_get(monkeypatch, lambda u, kw: Resp({"results": pages[kw["params"]["page"]]}))
    out = openverse.Openverse().search("portrait", 6)
    assert len(out) == 6 and out[0].license == "BY-SA 4.0" and out[5].license == "CC0" and out[0].page == "https://page"
    assert len(calls) == 2


def test_flickr_splits_tags_and_upsizes(monkeypatch):
    items = [{"title": "A", "link": "https://flickr/p/1", "media": {"m": "https://live.staticflickr.com/1/2_abc_m.jpg"}, "author": 'nobody@flickr.com ("Pat")'},
             {"title": "no media", "media": {}}]
    calls = fake_get(monkeypatch, lambda u, kw: Resp({"items": items}))
    out = flickr.Flickr().search("jane  doe, portrait", 5)
    assert calls[0][1]["params"]["tags"] == "jane,doe,portrait"
    assert out[0].url.endswith("_abc_b.jpg") and out[0].thumb.endswith("_m.jpg") and out[0].creator == "Pat" and len(out) == 1


def test_brave_defensive_parsing(monkeypatch):
    fake_get(monkeypatch, lambda u, kw: Resp({"results": [
        {"title": "ok", "url": "https://page", "properties": {"url": "https://img/1.jpg"}, "thumbnail": {"src": "https://t/1.jpg"}},
        {"title": "no image url", "properties": {}}, {"title": "relative", "properties": {"url": "/x.jpg"}}]}))
    out = brave.Brave().search("x", 5)
    assert [c.url for c in out] == ["https://img/1.jpg"] and out[0].page == "https://page"
    assert brave.Brave().experimental


def test_yahoo_extracts_unescaped_json_fragments(monkeypatch):
    page = ('<li data="{&quot;iurl&quot;:&quot;https:\\/\\/a.example\\/1.jpg&quot;,&quot;rurl&quot;:&quot;https:\\/\\/site\\/p1&quot;,&quot;tit&quot;:&quot;&lt;b&gt;Jane&lt;/b&gt; Doe&quot;}">'
            '<li data="{&quot;iurl&quot;:&quot;https:\\/\\/a.example\\/1.jpg&quot;}"><li data="{&quot;iurl&quot;:&quot;https:\\/\\/b.example\\/2.jpg&quot;}">')
    seq = iter([Resp(text=page), Resp(text="<html>no more</html>")])
    fake_get(monkeypatch, lambda u, kw: next(seq))
    out = yahoo.Yahoo().search("x", 10)
    assert [c.url for c in out] == ["https://a.example/1.jpg", "https://b.example/2.jpg"]      # duplicate within the page dropped
    assert out[0].title == "Jane Doe" and out[0].page == "https://site/p1"


def test_ddgs_backends(monkeypatch):
    import ddgs
    seen = []

    class FakeDDGS:
        def images(self, q, **kw):
            seen.append(kw)
            return [{"image": "https://i/1.jpg", "thumbnail": "t", "title": "T", "url": "https://p"}, {"title": "broken"}]
    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    from posefinder.sources.duckduckgo import Bing, DuckDuckGo
    assert [c.url for c in Bing().search("x", 3)] == ["https://i/1.jpg"] and seen[-1]["backend"] == "bing"
    DuckDuckGo().search("x", 3)
    assert seen[-1]["backend"] == "duckduckgo" and seen[-1]["max_results"] == 3


def test_registry_describe():
    d = registry.describe(registry.build({"google": {}}))
    assert list(d)[:2] == ["duckduckgo", "bing"] and set(d) >= {"wikimedia", "openverse", "flickr", "brave", "yahoo", "google"}
    assert not d["google"]["available"] and d["google"]["needs_key"] and d["brave"]["experimental"]
    assert d["duckduckgo"]["default"] and not d["flickr"]["default"]
    assert registry.describe(registry.build({"google": {"api_key": "k", "cx": "c"}}))["google"]["available"]


# ---- orchestration --------------------------------------------------------------------------------------------------
class Fake(ImageSource):
    def __init__(self, name, result=None, error=None, delay=0.0, ok=True):
        self.name, self.label, self._r, self._e, self._d, self._ok = name, name.title(), result or [], error, delay, ok

    def available(self):
        return (self._ok, "" if self._ok else "needs a key")

    def search(self, q, n):
        time.sleep(self._d)
        if self._e:
            raise self._e
        return self._r


def test_search_many_tolerates_failures_and_timeouts():
    engines = {"a": Fake("a", [Candidate("https://x/1.jpg", source="a")]), "b": Fake("b", error=RuntimeError("boom")),
               "c": Fake("c", delay=3), "d": Fake("d", ok=False), "e": Fake("e", [])}
    found, notes = registry.search_many(engines, ["a", "b", "c", "d", "e", "nope"], "q", 5, timeout=0.6)
    assert list(found) == ["a"] or set(found) == {"a", "e"}
    text = " | ".join(notes)
    assert "failed" in text and "boom" in text and "timed out" in text and "needs a key" in text and "unknown engine" in text and "no results" in text


def test_test_all_reports_each_engine():
    engines = {"ok": Fake("ok", [Candidate("u")]), "bad": Fake("bad", error=ValueError("nope")), "empty": Fake("empty", []), "key": Fake("key", ok=False)}
    r = registry.test_all(engines, timeout=5)
    assert r["ok"]["ok"] and r["bad"] == {"ok": False, "count": 0, "ms": r["bad"]["ms"], "error": "ValueError: nope"}
    assert not r["empty"]["ok"] and r["empty"]["error"] == "no results" and r["key"]["error"] == "needs a key"


def test_dedupe_keeps_largest_copy_and_distinct_images(tmp_path):
    from PIL import ImageFilter
    blob = lambda: Image.effect_noise((200, 200), 80).convert("RGB").filter(ImageFilter.GaussianBlur(14))   # smooth, photo-like
    base = blob()
    other = blob().transpose(Image.FLIP_TOP_BOTTOM)
    big, small, diff = tmp_path / "big.png", tmp_path / "small.jpg", tmp_path / "other.png"
    base.resize((800, 800)).save(big); base.resize((100, 100)).save(small, quality=60); other.save(diff)
    assert dedupe.hamming(dedupe.dhash(str(big)), dedupe.dhash(str(small))) <= 6
    kept = dedupe.dedupe([str(small), str(diff), str(big)])
    assert str(big) in kept and str(small) not in kept and str(diff) in kept and len(kept) == 2
    (tmp_path / "bad.jpg").write_bytes(b"nope")
    assert str(tmp_path / "bad.jpg") in dedupe.dedupe([str(tmp_path / "bad.jpg")])   # unreadable files never crash the merge


def test_collect_merges_urls_downloads_and_notes_failures(tmp_path):
    img = tmp_path / "a.png"; Image.effect_noise((64, 64), 50).convert("RGB").save(img)
    img2 = tmp_path / "b.png"; Image.effect_noise((64, 64), 50).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT).save(img2)
    same = Candidate("https://Site.com/p/1.jpg?x=1", source="a", license="CC0")
    engines = {"a": Fake("a", [same, Candidate("https://site.com/p/2.jpg", source="a"), Candidate("https://dead/3.jpg", source="a")]),
               "b": Fake("b", [Candidate("http://www.site.com/p/1.jpg#frag", source="b")])}
    files = {"https://Site.com/p/1.jpg?x=1": str(img), "https://site.com/p/2.jpg": str(img2)}
    hits, notes = collect_mod.collect(engines, ["a", "b"], "q", 5, fetcher=lambda u: files.get(u))
    assert [h[1].url for h in hits] == ["https://Site.com/p/1.jpg?x=1", "https://site.com/p/2.jpg"]
    assert hits[0][2] == ["a", "b"] and hits[0][1].license == "CC0"       # found by both engines
    assert any("1 of 3 images could not be downloaded" in n for n in notes)


# ---- through the HTTP API ---------------------------------------------------------------------------------------------
SAMPLES = os.environ.get("POSEFINDER_SAMPLES") or (glob.glob("/tmp/claude-0/*/*/scratchpad/real") or [""])[0]


def test_api_status_lists_engines_and_test_endpoint(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from posefinder import app as appmod
    c = TestClient(appmod.app)
    st = c.get("/api/status").json()["sources"]
    assert st["duckduckgo"]["default"] and st["google"]["needs_key"] and "wikimedia" in st
    monkeypatch.setattr(appmod, "sources", lambda: {"x": Fake("x", [Candidate("u")]), "y": Fake("y", error=OSError("blocked"))})
    r = c.post("/api/engines/test").json()
    assert r["x"]["ok"] and not r["y"]["ok"] and "blocked" in r["y"]["error"]


@pytest.mark.skipif(not SAMPLES or not os.path.exists(os.path.join(SAMPLES, "obama.jpg")), reason="no sample photos")
def test_api_web_search_end_to_end_with_attribution(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from posefinder import app as appmod
    from posefinder.index.store import Store
    monkeypatch.setattr(appmod, "store", Store(tmp_path / "i.sqlite"))
    monkeypatch.setattr(appmod, "CACHE", tmp_path)
    src = {"https://e/1.jpg": "lena.jpg", "https://e/2.jpg": "obama2.jpg", "https://e/3.jpg": "lena.jpg"}   # 1 and 3 are the same photo
    def fetcher(url):
        if url not in src:
            return None
        dst = tmp_path / (url.split("/")[-1])
        shutil.copy(os.path.join(SAMPLES, src[url]), dst)
        return str(dst)
    real = collect_mod.collect
    monkeypatch.setattr(appmod, "collect", lambda *a, **k: real(*a, fetcher=fetcher, **k))
    monkeypatch.setattr(appmod, "sources", lambda: {
        "one": Fake("one", [Candidate("https://e/1.jpg", source="one", page="https://page/1", license="CC BY 2.0", creator="Ann"), Candidate("https://e/2.jpg", source="one")]),
        "two": Fake("two", [Candidate("https://e/3.jpg", source="two")])})
    appmod.allowed_roots.add(str(tmp_path))
    c = TestClient(appmod.app)
    body = {"criteria": dict(yaw=30, pitch=-12, roll=3, allow_mirror=False), "folders": [], "use_web": ["one", "two"], "query": "lena"}
    res = c.post("/api/search", json=body).json()
    assert len(res["results"]) == 2 and any("duplicate" in n for n in res["notes"])
    top = res["results"][0]
    assert top["web"]["license"] == "CC BY 2.0" and top["web"]["page"] == "https://page/1" and top["web"]["engine"] == "one"
    assert c.post("/api/search", json={**body, "query": "  "}).json()["notes"] == ["Type a web search query to search online."]
