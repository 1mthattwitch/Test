"""Google Programmable Search (Custom Search JSON API). Needs api_key + cx; free quota ~100 queries/day."""
import httpx

from .base import Candidate, ImageSource


class GoogleCSE(ImageSource):
    name = "google"
    label = "Google (needs API key)"
    needs_key = True

    def __init__(self, api_key="", cx=""):
        self.api_key, self.cx = api_key, cx

    def available(self):
        if not (self.api_key and self.cx):
            return False, "Add google.api_key and google.cx to config.toml"
        return True, ""

    def search(self, query, n):
        out = []
        for start in range(1, min(n, 100) + 1, 10):  # API returns max 10 per request
            r = httpx.get(
                "https://www.googleapis.com/customsearch/v1",
                params={"key": self.api_key, "cx": self.cx, "q": query, "searchType": "image",
                        "num": min(10, n - len(out)), "start": start},
                timeout=20,
            )
            r.raise_for_status()
            items = r.json().get("items", [])
            for it in items:
                out.append(Candidate(url=it["link"], thumb=it.get("image", {}).get("thumbnailLink"),
                                     title=it.get("title", ""), source="google",
                                     page=it.get("image", {}).get("contextLink", "")))
            if not items or len(out) >= n:
                break
        return out
