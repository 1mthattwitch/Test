from .base import Candidate, ImageSource


class DuckDuckGo(ImageSource):
    name = "duckduckgo"

    def available(self):
        try:
            import ddgs  # noqa: F401
            return True, ""
        except ImportError:
            return False, "pip install ddgs"

    def search(self, query, n):
        from ddgs import DDGS

        out = []
        for r in DDGS().images(query, max_results=n):
            out.append(Candidate(url=r["image"], thumb=r.get("thumbnail"), title=r.get("title", ""), source="duckduckgo"))
        return out
