"""Web search -> local files: query engines in parallel, merge duplicates, download in parallel."""
import re
from concurrent.futures import ThreadPoolExecutor

from .dedupe import dedupe
from .fetcher import fetch
from .registry import search_many


def norm_url(u: str) -> str:
    u = re.sub(r"^https?://(www\.)?", "", u.strip().lower())
    return re.sub(r"[?#].*$", "", u).rstrip("/")


def collect(engines: dict, names, query: str, n: int, fetcher=fetch, workers: int = 8):
    """Returns ([(local_path, Candidate, [engines that found it])], notes)."""
    found, notes = search_many(engines, names, query, n)
    merged: dict[str, tuple] = {}
    for name in names:                       # keep the order the user ticked them in
        for c in found.get(name, []):
            key = norm_url(c.url)
            if key in merged:
                merged[key][1].append(name)
            else:
                merged[key] = (c, [name])
    items = list(merged.values())
    if not items:
        return [], notes
    with ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(lambda it: fetcher(it[0].url), items))
    ok = [(p, c, eng) for p, (c, eng) in zip(paths, items) if p]
    if len(ok) < len(items):
        notes.append(f"{len(items) - len(ok)} of {len(items)} images could not be downloaded (removed, blocked or not an image).")
    by_path = {p: (c, eng) for p, c, eng in ok}
    kept = dedupe([p for p, _, _ in ok])
    if len(kept) < len(ok):
        notes.append(f"{len(ok) - len(kept)} duplicate photos (same picture from different engines) were merged.")
    return [(p, by_path[p][0], by_path[p][1]) for p in kept], notes
