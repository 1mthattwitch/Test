"""Optional local vision-language model (Ollama or any OpenAI-compatible local server).

Used only as a second pass on the top-N geometric matches: natural-language pose search,
verification/re-rank and captions. Every call degrades gracefully if the server is down.
"""
import base64
import io
import json
import re

import httpx
from PIL import Image

RECOMMENDED = [
    {"model": "qwen2.5vl:7b", "note": "Best all-round for pose/spatial questions. ~8 GB VRAM."},
    {"model": "gemma3:4b", "note": "Good quality for its size; modest GPUs and laptops."},
    {"model": "minicpm-v", "note": "Strong on detail and small faces."},
    {"model": "llama3.2-vision", "note": "11B alternative if you have 12+ GB VRAM."},
    {"model": "moondream", "note": "Tiny/fast for CPU-only and bulk captions; weaker on subtle angles."},
]

PROMPT = """You are helping a photo retoucher find a photo where the subject is posed a certain way.
Target pose: "{target}"
Look at the main person in the image. Reply with ONLY a JSON object:
{{"facing": "<where the head points relative to camera, e.g. 'three-quarter left'>",
  "gaze": "<where the eyes look>", "caption": "<one short sentence: pose, expression, crop>",
  "match_score": <integer 0-10, how well the pose matches the target>}}"""

CAPTION_PROMPT = """Describe the main person's pose in ONE short sentence: head direction, gaze direction, body angle, expression, crop. No preamble."""


def _jpeg_b64(path, max_side=768):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


class VLM:
    def __init__(self, base_url="http://localhost:11434", model="", api="ollama", timeout=120):
        self.base_url, self.model, self.api, self.timeout = base_url.rstrip("/"), model, api, timeout

    def models(self) -> list[str]:
        try:
            if self.api == "ollama":
                r = httpx.get(f"{self.base_url}/api/tags", timeout=3)
                return [m["name"] for m in r.json().get("models", [])]
            r = httpx.get(f"{self.base_url}/v1/models", timeout=3)
            return [m["id"] for m in r.json().get("data", [])]
        except Exception:  # noqa: BLE001
            return []

    def available(self) -> bool:
        return bool(self.models())

    def _ask(self, prompt: str, path: str, want_json: bool) -> str:
        b64 = _jpeg_b64(path)
        if self.api == "ollama":
            body = {"model": self.model, "stream": False, "options": {"temperature": 0},
                    "messages": [{"role": "user", "content": prompt, "images": [b64]}]}
            if want_json:
                body["format"] = "json"
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
            return r.json()["message"]["content"]
        body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}]}
        r = httpx.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def judge(self, path: str, target: str) -> dict | None:
        """Return {facing,gaze,caption,match_score(0..1)} or None on any failure."""
        try:
            return parse_judgement(self._ask(PROMPT.format(target=target), path, True))
        except Exception:  # noqa: BLE001
            return None

    def caption(self, path: str) -> str | None:
        try:
            return self._ask(CAPTION_PROMPT, path, False).strip()
        except Exception:  # noqa: BLE001
            return None


def parse_judgement(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        d["match_score"] = max(0.0, min(10.0, float(d.get("match_score", 0)))) / 10.0
        return d
    except (ValueError, TypeError):
        return None
