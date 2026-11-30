from .base import Candidate, ImageSource


class _Ddgs(ImageSource):
    """Image search through the `ddgs` library (no API key). Subclasses choose the backend."""

    backend = "duckduckgo"

    def available(self):
        try:
            import ddgs  # noqa: F401
            return True, ""
        except ImportError:
            return False, "pip install ddgs"

    def search(self, query, n):
        from ddgs import DDGS

        out = []
        for r in DDGS().images(query, backend=self.backend, max_results=n):
            if not r.get("image"):
                continue
            out.append(Candidate(url=r["image"], thumb=r.get("thumbnail"), title=r.get("title", ""),
                                 source=self.name, page=r.get("url", "")))
        return out


class DuckDuckGo(_Ddgs):
    name, label, backend = "duckduckgo", "DuckDuckGo", "duckduckgo"


class Bing(_Ddgs):
    name, label, backend = "bing", "Bing", "bing"
