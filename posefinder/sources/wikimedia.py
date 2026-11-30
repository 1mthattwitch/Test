import re

from . import http
from .base import Candidate, ImageSource

TAG = re.compile(r"<[^>]+>")


class WikimediaCommons(ImageSource):
    """Wikimedia Commons: free open API, licences included. Strong for public figures."""

    name, label = "wikimedia", "Wikimedia Commons"

    def search(self, query, n):
        r = http.get("https://commons.wikimedia.org/w/api.php", headers={"User-Agent": http.API_UA}, params={
            "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": 6, "gsrlimit": min(n, 50), "prop": "imageinfo",
            "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 1600})
        pages = (r.json().get("query") or {}).get("pages") or {}
        out = []
        for p in sorted(pages.values(), key=lambda p: p.get("index", 0)):
            info = (p.get("imageinfo") or [{}])[0]
            if not info.get("mime", "").startswith("image/") or info.get("mime") == "image/svg+xml":
                continue
            meta = info.get("extmetadata") or {}
            val = lambda k: TAG.sub("", (meta.get(k) or {}).get("value", "")).strip()
            out.append(Candidate(url=info.get("thumburl") or info["url"], thumb=info.get("thumburl"),
                                 title=p.get("title", "").removeprefix("File:"), source=self.name,
                                 page=info.get("descriptionurl", ""), license=val("LicenseShortName"), creator=val("Artist")))
        return out[:n]
