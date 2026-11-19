"""Download web candidates into cache/ (dedup by URL hash). Skips non-images and huge files."""
import hashlib
import mimetypes

import httpx

from ..paths import CACHE

MAX_BYTES = 25 * 1024 * 1024
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PoseFinder)"}


def fetch(url: str, client: httpx.Client | None = None) -> str | None:
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    for existing in CACHE.glob(h + ".*"):
        return str(existing)
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=20, headers=HEADERS)
    try:
        r = client.get(url)
        ctype = r.headers.get("content-type", "").split(";")[0].strip()
        if r.status_code != 200 or not ctype.startswith("image/") or len(r.content) > MAX_BYTES:
            return None
        ext = mimetypes.guess_extension(ctype) or ".jpg"
        dest = CACHE / f"{h}{'.jpg' if ext == '.jpe' else ext}"
        dest.write_bytes(r.content)
        return str(dest)
    except Exception:  # noqa: BLE001
        return None
    finally:
        if own:
            client.close()
