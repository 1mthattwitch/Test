import re

from . import http
from .base import Candidate, ImageSource


class Flickr(ImageSource):
    """Flickr public photo feed (no key). The feed only supports tag search, so the query is split into tags."""

    name, label = "flickr", "Flickr (tags)"

    def search(self, query, n):
        tags = ",".join(t for t in re.split(r"[\s,]+", query.strip()) if t)
        r = http.get("https://www.flickr.com/services/feeds/photos_public.gne",
                     params={"tags": tags, "tagmode": "all", "format": "json", "nojsoncallback": 1})
        out = []
        for it in (r.json().get("items") or [])[:n]:
            m = (it.get("media") or {}).get("m", "")
            if not m:
                continue
            big = re.sub(r"_m(\.\w+)$", r"_b\1", m)    # 1024 px version of the same photo
            out.append(Candidate(url=big, thumb=m, title=it.get("title", ""), source=self.name, page=it.get("link", ""),
                                 creator=re.sub(r'^nobody@flickr.com \("(.*)"\)$', r"\1", it.get("author", ""))))
        return out
