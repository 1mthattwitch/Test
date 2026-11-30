"""Tiny shared HTTP client settings for engines that talk to a site directly."""
import httpx

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
API_UA = "PoseFinder/1.0 (personal photo-pose search tool)"   # Wikimedia asks for a descriptive agent


def get(url, *, params=None, headers=None, timeout=15.0):
    h = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.8"}
    h.update(headers or {})
    r = httpx.get(url, params=params, headers=h, timeout=timeout, follow_redirects=True)
    r.raise_for_status()
    return r
