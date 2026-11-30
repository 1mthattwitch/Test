from dataclasses import dataclass


@dataclass
class Candidate:
    url: str                 # direct image URL
    thumb: str | None = None
    title: str = ""
    source: str = ""         # engine name
    page: str = ""           # web page the image was found on (for attribution / licensing checks)
    license: str = ""
    creator: str = ""


class ImageSource:
    """One image search engine. Subclass, set the class attributes, implement search()."""

    name = "base"
    label = "Base"
    needs_key = False
    experimental = False     # HTML scrapers that may break when the site changes

    def available(self) -> tuple[bool, str]:
        return True, ""

    def search(self, query: str, n: int) -> list[Candidate]:
        raise NotImplementedError
