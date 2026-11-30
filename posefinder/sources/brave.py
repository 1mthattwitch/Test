from . import http
from .base import Candidate, ImageSource


class Brave(ImageSource):
    """Brave image search through its web endpoint. Experimental: the format is not a public API."""

    name, label, experimental = "brave", "Brave", True

    def search(self, query, n):
        r = http.get("https://search.brave.com/api/images", params={"q": query, "spellcheck": 0, "source": "web"},
                     headers={"Accept": "application/json"})
        out = []
        for it in (r.json().get("results") or []):
            url = (it.get("properties") or {}).get("url") or ""
            if not url.startswith("http"):
                continue
            out.append(Candidate(url=url, thumb=(it.get("thumbnail") or {}).get("src"), title=it.get("title", ""),
                                 source=self.name, page=it.get("url", "")))
            if len(out) >= n:
                break
        return out
