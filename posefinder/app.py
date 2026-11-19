import hashlib
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import config as configmod
from .analysis import identity
from .analysis.detector import get_detector, load_image
from .analysis.vlm import RECOMMENDED, VLM
from .index.scanner import Scanner, analyze_file, list_images
from .index.store import Store
from .matching.rerank import blend
from .matching.scorer import Criteria, best_match
from .paths import CACHE, EXPORTS, ROOT
from .sources.duckduckgo import DuckDuckGo
from .sources.fetcher import fetch
from .sources.google_cse import GoogleCSE

cfg = configmod.load()
store = Store()
scanner = Scanner(store)
app = FastAPI(title="Pose Finder")
allowed_roots: set[str] = {str(CACHE), str(EXPORTS)} | {str(Path(f).resolve()) for f in cfg["folders"]}
reference: dict = {}  # last uploaded reference (features + temp path)


def sources():
    return {"duckduckgo": DuckDuckGo(), "google": GoogleCSE(cfg["google"]["api_key"], cfg["google"]["cx"])}


def vlm_client(model=None):
    v = cfg["vlm"]
    return VLM(v["base_url"], model or v["model"], v["api"])


def allow(path: str) -> str:
    p = str(Path(path).resolve())
    n = os.path.normcase(p)
    if not any(n == os.path.normcase(r) or n.startswith(os.path.normcase(r) + os.sep) for r in allowed_roots):
        raise HTTPException(403, "Path is outside the folders you selected")
    return p


class FolderReq(BaseModel):
    folders: list[str]


class SearchReq(BaseModel):
    criteria: dict
    folders: list[str] = []
    use_web: list[str] = []          # "duckduckgo", "google"
    query: str = ""
    web_count: int = 30
    limit: int = 60
    min_score: float = 0.0
    same_person: bool = False
    same_person_threshold: float = 0.4
    vlm: dict = {}                   # {enabled, model, target, weight, top_n}


@app.get("/api/status")
def status():
    src = {k: dict(zip(("available", "reason"), s.available())) for k, s in sources().items()}
    v = vlm_client()
    ident = identity.available()
    return {"sources": src, "vlm": {"models": v.models(), "recommended": RECOMMENDED, "default": cfg["vlm"]["model"]},
            "identity": {"available": ident[0], "reason": ident[1]}, "folders": cfg["folders"]}


@app.post("/api/reference")
async def set_reference(file: UploadFile = File(...)):
    data = await file.read()
    try:
        rgb = load_image(data)
    except Exception:
        raise HTTPException(400, "Could not read that image")
    feats = get_detector().analyze(rgb)
    dest = CACHE / "reference.jpg"
    Image.fromarray(rgb).save(dest, quality=92)
    reference.clear()
    reference.update(features=feats, path=str(dest))
    return {"features": feats.to_dict()}


@app.post("/api/index")
def index(req: FolderReq):
    resolved = []
    for f in req.folders:
        if not Path(f).is_dir():
            raise HTTPException(400, f"Not a folder: {f}")
        resolved.append(str(Path(f).resolve()))  # same form search() uses, so cached paths always match
        allowed_roots.add(resolved[-1])
    j = scanner.start(resolved)
    return {"total": j.total, "running": j.running}


@app.get("/api/index/progress")
def progress():
    j = scanner.job
    return {"total": j.total, "done": j.done, "running": j.running, "error": j.error} if j else {"running": False, "total": 0, "done": 0}


@app.post("/api/index/cancel")
def cancel():
    scanner.cancel()
    return {"ok": True}


@app.post("/api/search")
def search(req: SearchReq):
    c = Criteria(**req.criteria)
    pool = []  # (path, features, origin)
    notes = []
    for f in req.folders:
        root = str(Path(f).resolve())
        allowed_roots.add(root)
        n_total = sum(1 for _ in list_images(root))
        cached = list(store.under(root))
        pool += [(p, ft, "folder") for p, ft in cached]
        if n_total > len(cached):
            notes.append(f"{n_total - len(cached)} images in {f} are not indexed yet. Run Index folder first.")
    srcs = sources()
    for name in req.use_web:
        s = srcs.get(name)
        ok, why = (s.available() if s else (False, "unknown source"))
        if not ok:
            notes.append(f"{name}: {why}")
            continue
        try:
            cands = s.search(req.query, req.web_count)
        except Exception as e:  # noqa: BLE001
            notes.append(f"{name}: search failed ({type(e).__name__}); are you offline?")
            continue
        for cand in cands:
            local = fetch(cand.url)
            if local:
                ft = analyze_file(local, store)
                if ft:
                    pool.append((local, ft, name + "|" + cand.url))
    allowed_roots.add(str(CACHE))

    results = []
    for path, ft, origin in pool:
        m = best_match(ft, c)
        if m and m.score >= req.min_score:
            face = ft.faces[m.face_index]
            results.append({"path": path, "origin": origin, "score": m.score, "geo_score": m.score, "mirrored": m.mirrored,
                            "detail": m.detail, "width": ft.width, "height": ft.height, "face_px": face.face_px,
                            "yaw": face.yaw, "pitch": face.pitch, "roll": face.roll, "gaze_yaw": face.gaze_yaw})
    results.sort(key=lambda r: -r["score"])

    if req.same_person and reference:
        ok, why = identity.available()
        if not ok:
            notes.append(why)
        else:
            ref_emb = identity.embed_largest(load_image(reference["path"]))
            keep = []
            for r in results[:150]:
                e = identity.embed_largest(load_image(r["path"]))
                if e is not None and ref_emb is not None:
                    r["identity"] = identity.similarity(ref_emb, e)
                    if r["identity"] >= req.same_person_threshold:
                        keep.append(r)
            results = keep

    v = req.vlm
    if v.get("enabled") and v.get("target"):
        client = vlm_client(v.get("model"))
        if not client.available():
            notes.append("Local VLM not reachable; showing geometry-only ranking.")
        else:
            for r in results[: int(v.get("top_n", 20))]:
                j = client.judge(r["path"], v["target"])
                if j:
                    r["vlm"] = j
                    r["score"] = blend(r["geo_score"], j["match_score"], float(v.get("weight", 0.5)))
            results.sort(key=lambda r: -r["score"])
    return {"results": results[: req.limit], "notes": notes, "searched": len(pool)}


@app.get("/api/image")
def image(path: str):
    return FileResponse(allow(path))


@app.get("/api/thumb")
def thumb(path: str, size: int = 360):
    p = allow(path)
    out = CACHE / "thumbs"
    out.mkdir(exist_ok=True)
    key = out / (hashlib.sha1(f"{p}|{os.stat(p).st_mtime}|{size}".encode()).hexdigest()[:20] + ".jpg")
    if not key.exists():
        img = Image.open(p)
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((size, size))
        img.save(key, quality=82)
    return FileResponse(key)


class PathsReq(BaseModel):
    paths: list[str]


@app.post("/api/export")
def export(req: PathsReq):
    done = []
    for p in req.paths:
        src = Path(allow(p))
        dest = EXPORTS / src.name
        i = 1
        while dest.exists():
            dest = EXPORTS / f"{src.stem}_{i}{src.suffix}"
            i += 1
        shutil.copy2(src, dest)
        done.append(str(dest))
    return {"exported": done, "folder": str(EXPORTS)}


class PathReq(BaseModel):
    path: str


@app.post("/api/reveal")
def reveal(req: PathReq):
    p = allow(req.path)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", p])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", p])
    else:
        subprocess.Popen(["xdg-open", str(Path(p).parent)])
    return {"ok": True}


app.mount("/", StaticFiles(directory=str(ROOT / "posefinder" / "web"), html=True), name="web")


def main():
    host, port = cfg["server"]["host"], cfg["server"]["port"]
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
