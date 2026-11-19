from dataclasses import dataclass


@dataclass
class Candidate:
    url: str
    thumb: str | None = None
    title: str = ""
    source: str = ""


class ImageSource:
    name = "base"

    def available(self) -> tuple[bool, str]:
        return True, ""

    def search(self, query: str, n: int) -> list[Candidate]:
        raise NotImplementedError
