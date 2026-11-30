"""All image search engines in one place. To add an engine: write a class in sources/, list it in ENGINE_CLASSES."""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .brave import Brave
from .duckduckgo import Bing, DuckDuckGo
from .flickr import Flickr
from .google_cse import GoogleCSE
from .openverse import Openverse
from .wikimedia import WikimediaCommons
from .yahoo import Yahoo

# Order = display order. The first four are the dependable, no-key engines.
ENGINE_CLASSES = [DuckDuckGo, Bing, WikimediaCommons, Openverse, Flickr, Brave, Yahoo, GoogleCSE]
DEFAULT_ON = ("duckduckgo", "bing")


def build(cfg: dict | None = None) -> dict:
    g = (cfg or {}).get("google", {})
    out = {}
    for cls in ENGINE_CLASSES:
        out[cls.name] = cls(g.get("api_key", ""), g.get("cx", "")) if cls is GoogleCSE else cls()
    return out


def describe(engines: dict) -> dict:
    d = {}
    for name, e in engines.items():
        ok, why = e.available()
        d[name] = {"available": ok, "reason": why, "label": e.label, "experimental": e.experimental,
                   "needs_key": e.needs_key, "default": name in DEFAULT_ON}
    return d


def search_many(engines: dict, names, query: str, n: int, timeout: float = 25.0):
    """Query several engines in parallel. Returns (candidates_by_engine, notes). A failing engine only adds a note."""
    notes, found = [], {}
    todo = []
    for name in names:
        e = engines.get(name)
        ok, why = e.available() if e else (False, "unknown engine")
        if not ok:
            notes.append(f"{name}: {why}")
        else:
            todo.append(e)
    if not todo:
        return found, notes
    with ThreadPoolExecutor(len(todo)) as ex:
        futs = {ex.submit(e.search, query, n): e for e in todo}
        try:
            for f in as_completed(futs, timeout=timeout):
                e = futs[f]
                try:
                    found[e.name] = f.result()
                    if not found[e.name]:
                        notes.append(f"{e.label}: no results")
                except Exception as err:  # noqa: BLE001
                    notes.append(f"{e.label}: failed ({_short(err)}); offline or blocked?")
        except TimeoutError:
            for f, e in futs.items():
                if not f.done():
                    notes.append(f"{e.label}: timed out")
    return found, notes


def test_all(engines: dict, query: str = "portrait", timeout: float = 15.0) -> dict:
    """One-result probe per engine, for the 'Test engines' button."""
    res = {}

    def probe(e):
        t = time.time()
        try:
            c = e.search(query, 1)
            return {"ok": bool(c), "count": len(c), "ms": int((time.time() - t) * 1000), "error": "" if c else "no results"}
        except Exception as err:  # noqa: BLE001
            return {"ok": False, "count": 0, "ms": int((time.time() - t) * 1000), "error": _short(err)}

    usable = {n: e for n, e in engines.items() if e.available()[0]}
    for n, e in engines.items():
        if n not in usable:
            res[n] = {"ok": False, "count": 0, "ms": 0, "error": e.available()[1]}
    with ThreadPoolExecutor(max(1, len(usable))) as ex:
        futs = {ex.submit(probe, e): n for n, e in usable.items()}
        try:
            for f in as_completed(futs, timeout=timeout):
                res[futs[f]] = f.result()
        except TimeoutError:
            pass
    for n in usable:
        res.setdefault(n, {"ok": False, "count": 0, "ms": int(timeout * 1000), "error": "timed out"})
    return res


def _short(err: Exception) -> str:
    s = f"{type(err).__name__}: {err}".strip()
    return s[:120]
