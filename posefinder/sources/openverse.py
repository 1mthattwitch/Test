from . import http
from .base import Candidate, ImageSource


class Openverse(ImageSource):
    """Openverse: openly licensed images, anonymous API (rate limited), licence and creator included."""

    name, label = "openverse", "Openverse (CC licensed)"

    def search(self, query, n):
        out, page = [], 1
        while len(out) < n and page <= 5:
            r = http.get("https://api.openverse.org/v1/images/", headers={"User-Agent": http.API_UA},
                         params={"q": query, "page": page, "page_size": min(20, n - len(out) + 5)})
            results = r.json().get("results") or []
            if not results:
                break
            for it in results:
                if not it.get("url"):
                    continue
                lic = " ".join(x for x in (str(it.get("license", "")).upper(), str(it.get("license_version") or "")) if x)
                out.append(Candidate(url=it["url"], thumb=it.get("thumbnail"), title=it.get("title") or "", source=self.name,
                                     page=it.get("foreign_landing_url", ""), license=lic, creator=it.get("creator") or ""))
            page += 1
        return out[:n]
