import html
import re

from . import http
from .base import Candidate, ImageSource

ITEM = re.compile(r'"iurl":"(?P<iurl>[^"]+)"(?:.*?"rurl":"(?P<rurl>[^"]*)")?(?:.*?"tit":"(?P<tit>[^"]*)")?', re.S)


class Yahoo(ImageSource):
    """Yahoo image search (HTML scrape). Experimental: breaks when Yahoo changes its markup."""

    name, label, experimental = "yahoo", "Yahoo", True

    def search(self, query, n):
        out, seen, start = [], set(), 1
        while len(out) < n and start < 200:
            page = html.unescape(http.get("https://images.search.yahoo.com/search/images", params={"p": query, "b": start, "ei": "UTF-8"}).text)
            found = 0
            for m in ITEM.finditer(page):
                url = m.group("iurl").replace("\\/", "/")
                if url in seen or not url.startswith("http"):
                    continue
                seen.add(url); found += 1
                out.append(Candidate(url=url, title=re.sub(r"<[^>]+>", "", m.group("tit") or ""), source=self.name,
                                     page=(m.group("rurl") or "").replace("\\/", "/")))
            if not found:
                break
            start += 30
        return out[:n]
