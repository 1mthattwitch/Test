"""Find AI models already on the user's disks (e.g. an L: drive) so nothing needs re-downloading.

Detects: Ollama model stores, loose GGUF files (with their mmproj vision projector), llama-server binaries,
InsightFace weights (buffalo_l), and counts other checkpoints. Scans are bounded (depth + time) and never
descend into model stores or system folders.
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..paths import DATA

SKIP_DIRS = {"$recycle.bin", "system volume information", "windows", "program files", "program files (x86)",
             "programdata", "node_modules", "__pycache__", "site-packages", ".git", "appdata"}
VISION_HINT = re.compile(r"(vl|vision|llava|moondream|minicpm-v|gemma3|bakllava|pixtral|paligemma|idefics|internvl|molmo|smolvlm|llama3\.2-vision)", re.I)
CHECKPOINT_EXT = {".safetensors", ".ckpt", ".pt", ".pth", ".bin"}


@dataclass
class LocalModel:
    kind: str                 # ollama | gguf | llama-server | insightface
    name: str
    path: str                 # file, or store root for ollama
    vision: bool = False
    size_bytes: int = 0
    extra: dict = field(default_factory=dict)  # ollama: store; gguf: mmproj; insightface: root


@dataclass
class ScanResult:
    models: list = field(default_factory=list)
    other_checkpoints: int = 0
    roots: list = field(default_factory=list)
    finished: float = 0.0
    truncated: bool = False


# ------------------------------------------------------------------ detection helpers
def _ollama_models(store: Path) -> list[LocalModel]:
    out = []
    man = store / "manifests"
    for dirpath, _, files in os.walk(man):
        for f in files:
            p = Path(dirpath) / f
            rel = p.relative_to(man).parts  # host / namespace / model / tag   (possibly nested namespaces)
            if len(rel) < 3:
                continue
            host, tag, model_parts = rel[0], rel[-1], rel[1:-1]
            name = "/".join(model_parts[1:] if (host == "registry.ollama.ai" and model_parts[0] == "library") else
                            ([host] + list(model_parts) if host != "registry.ollama.ai" else model_parts)) + ":" + tag
            size, projector = 0, False
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                for layer in m.get("layers", []) + ([m["config"]] if "config" in m else []):
                    size += int(layer.get("size", 0))
                    projector |= "projector" in layer.get("mediaType", "")
            except (OSError, ValueError):
                continue
            out.append(LocalModel("ollama", name, str(store), vision=projector or bool(VISION_HINT.search(name)),
                                  size_bytes=size, extra={"store": str(store), "projector": projector}))
    return out


def _gguf_models(dirpath: str, files: list[str]) -> list[LocalModel]:
    ggufs = [f for f in files if f.lower().endswith(".gguf")]
    projectors = [f for f in ggufs if "mmproj" in f.lower()]
    out = []
    models = [f for f in ggufs if "mmproj" not in f.lower()]
    for f in models:
        stem = re.sub(r"[-_.](q\d.*|f16|f32|bf16|fp16)$", "", Path(f).stem, flags=re.I).lower()
        mm = next((p for p in projectors if stem and stem[:12] in p.lower()), None) or (projectors[0] if len(projectors) == 1 and len(models) == 1 else None)
        full = os.path.join(dirpath, f)
        try:
            size = os.path.getsize(full)
        except OSError:
            size = 0
        out.append(LocalModel("gguf", Path(f).stem, full, vision=mm is not None, size_bytes=size,
                              extra={"mmproj": os.path.join(dirpath, mm) if mm else ""}))
    return out


def _is_insightface(dirpath: str, name: str, files: list[str]) -> LocalModel | None:
    if name.lower() == "buffalo_l" and any(f.endswith(".onnx") for f in files):
        p = Path(dirpath)
        root = str(p.parent.parent) if p.parent.name.lower() == "models" else ""
        return LocalModel("insightface", "buffalo_l", dirpath, extra={"root": root})
    return None


# ------------------------------------------------------------------ scan
def scan(roots, max_depth: int = 7, budget_s: float = 90.0) -> ScanResult:
    res = ScanResult(roots=[str(r) for r in roots])
    t0 = time.time()
    for root in roots:
        if not os.path.isdir(root):
            continue
        stack = [(str(root), 0)]
        while stack:
            if time.time() - t0 > budget_s:
                res.truncated = True
                break
            cur, depth = stack.pop()
            try:
                with os.scandir(cur) as it:
                    entries = list(it)
            except OSError:
                continue
            names = {e.name.lower() for e in entries}
            files = [e.name for e in entries if e.is_file(follow_symlinks=False)]
            dirs = [e for e in entries if e.is_dir(follow_symlinks=False)]
            base = os.path.basename(cur)
            if "manifests" in names and "blobs" in names:                      # Ollama store: read, don't descend
                res.models += _ollama_models(Path(cur))
                continue
            ins = _is_insightface(cur, base, files)
            if ins:
                res.models.append(ins)
                continue
            res.models += _gguf_models(cur, files)
            for f in files:
                low = f.lower()
                if low in ("llama-server.exe", "llama-server"):
                    res.models.append(LocalModel("llama-server", "llama-server", os.path.join(cur, f)))
                if os.path.splitext(low)[1] in CHECKPOINT_EXT and "mmproj" not in low:
                    try:
                        if os.path.getsize(os.path.join(cur, f)) > 50 * 2**20:
                            res.other_checkpoints += 1
                    except OSError:
                        pass
            if depth < max_depth:
                for d in dirs:
                    if d.name.lower() not in SKIP_DIRS and not d.name.startswith("."):
                        stack.append((d.path, depth + 1))
    res.finished = time.time()
    # vision-capable first, then smaller (faster) models
    res.models.sort(key=lambda m: (m.kind not in ("ollama", "gguf"), not m.vision, m.size_bytes))
    return res


# ------------------------------------------------------------------ cache + background scan
CACHE_FILE = DATA / "local_models.json"
_state = {"scanning": False}


def cached() -> dict:
    try:
        d = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {"models": [], "other_checkpoints": 0, "roots": [], "finished": 0, "truncated": False}
    d["scanning"] = _state["scanning"]
    return d


def start_scan(roots) -> bool:
    if _state["scanning"]:
        return False
    _state["scanning"] = True

    def work():
        try:
            r = scan(roots)
            d = asdict(r)
            CACHE_FILE.write_text(json.dumps(d), encoding="utf-8")
        finally:
            _state["scanning"] = False

    threading.Thread(target=work, daemon=True).start()
    return True


def default_roots(configured) -> list[str]:
    roots = list(configured)
    if os.name == "nt" and not roots:
        roots = [f"{c}:\\" for c in "LMNDEFG" if os.path.isdir(f"{c}:\\")]
    return roots


# ------------------------------------------------------------------ serving local models
def ensure_ollama(store: str | None, base_url="http://localhost:11434", wait_s=15) -> str:
    """Make sure an Ollama server is up. Returns "" if OK, else a human-readable problem."""
    def up():
        try:
            urllib.request.urlopen(base_url + "/api/tags", timeout=2).read()
            return True
        except Exception:  # noqa: BLE001
            return False

    if up():
        return ""
    import shutil
    exe = shutil.which("ollama")
    if not exe:
        return "Ollama is not installed or not running. Install it from ollama.com, or pick a GGUF model."
    env = dict(os.environ)
    if store:
        env["OLLAMA_MODELS"] = store
    subprocess.Popen([exe, "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(wait_s * 2):
        time.sleep(0.5)
        if up():
            return ""
    return "Started Ollama but it did not answer in time."


class LlamaServer:
    """Runs llama.cpp's OpenAI-compatible llama-server for a GGUF (+ mmproj) pair on demand."""

    def __init__(self, port: int = 8081):
        self.port, self.proc, self.key = port, None, None

    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _healthy(self) -> bool:
        try:
            return urllib.request.urlopen(self.base_url() + "/health", timeout=2).status == 200
        except Exception:  # noqa: BLE001
            return False

    def ensure(self, exe: str, gguf: str, mmproj: str, wait_s: int = 180) -> str:
        key = (exe, gguf, mmproj)
        if self.proc and self.proc.poll() is None and self.key == key and self._healthy():
            return ""
        self.stop()
        cmd = [exe, "-m", gguf, "--port", str(self.port), "--host", "127.0.0.1", "-c", "4096", "-ngl", "99"]
        if mmproj:
            cmd += ["--mmproj", mmproj]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            return f"Could not start llama-server: {e}"
        self.key = key
        for _ in range(wait_s * 2):
            if self.proc.poll() is not None:
                return "llama-server exited early (the model may not fit in memory)."
            if self._healthy():
                return ""
            time.sleep(0.5)
        return "llama-server did not become ready in time."

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None
