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
from .analysis import identity, localmodels
from .analysis.detector import get_detector, load_image
from .analysis.vlm import RECOMMENDED, VLM
from .analysis.localmodels import LlamaServer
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
llama = LlamaServer()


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


POSE_KEYS = ("yaw", "pitch", "roll", "gaze_yaw", "gaze_pitch", "body_yaw", "body_roll")


def with_override(path, ft):
    """Apply a pose the user corrected by hand (first/largest face + body). Returns (features, was_overridden)."""
    ov = store.get_override(path)
    if not ov or not ft.faces:
        return ft, False
    import copy
    ft = copy.deepcopy(ft)
    f = ft.faces[0]
    for k in ("yaw", "pitch", "roll", "gaze_yaw", "gaze_pitch"):
        if ov.get(k) is not None:
            setattr(f, k, float(ov[k]))
    f.approx, f.reliability = False, 1.0
    if ov.get("body_yaw") is not None or ov.get("body_roll") is not None:
        from .analysis.features import Body
        b = ft.body or Body(0.0, 0.0, 1.0)
        ft.body = Body(float(ov.get("body_yaw", b.yaw)), float(ov.get("body_roll", b.roll)), 1.0)
    return ft, True


def result_row(path, ft, m, origin=""):
    face = ft.faces[m.face_index]
    x, y, w, h = face.bbox
    return {"path": path, "origin": origin, "score": m.score, "geo_score": m.score, "mirrored": m.mirrored,
            "detail": m.detail, "width": ft.width, "height": ft.height, "face_px": face.face_px,
            "approx": face.approx, "reliability": face.reliability, "bbox": [x, y, w, h],
            "yaw": face.yaw, "pitch": face.pitch, "roll": face.roll,
            "gaze_yaw": face.gaze_yaw, "gaze_pitch": face.gaze_pitch,
            "body_yaw": ft.body.yaw if ft.body else None, "body_roll": ft.body.roll if ft.body else None}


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
        ft, manual = with_override(path, ft)
        m = best_match(ft, c)
        if m and m.score >= req.min_score:
            row = result_row(path, ft, m, origin)
            row["manual"] = manual
            results.append(row)
    results.sort(key=lambda r: -r["score"])

    if req.same_person and reference:
        ok, why = identity.available()
        if not ok:
            notes.append(why)
        else:
            found = next((m for m in localmodels.cached()["models"] if m["kind"] == "insightface" and m["extra"].get("root")), None)
            identity.set_root(found["extra"]["root"] if found else None)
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
        client, vnote = prepare_vlm(v)
        if client is None or (v.get("source") != "gguf" and not client.available()):
            notes.append("Local VLM not reachable; showing geometry-only ranking." + (f" ({vnote})" if vnote else ""))
        else:
            for r in results[: int(v.get("top_n", 20))]:
                j = client.judge(r["path"], v["target"])
                if j:
                    r["vlm"] = j
                    r["score"] = blend(r["geo_score"], j["match_score"], float(v.get("weight", 0.5)))
            results.sort(key=lambda r: -r["score"])
    return {"results": results[: req.limit], "notes": notes, "searched": len(pool)}


class RescoreReq(BaseModel):
    criteria: dict
    paths: list[str]


@app.post("/api/rescore")
def rescore(req: RescoreReq):
    """Re-rank already-analysed photos for a new target pose (no re-analysis, no web access): powers live posing."""
    c = Criteria(**req.criteria)
    out = []
    for p in req.paths:
        path = allow(p)
        ft = analyze_file(path, store)
        if not ft:
            continue
        ft, manual = with_override(path, ft)
        m = best_match(ft, c)
        if m:
            row = result_row(p, ft, m)
            row["manual"] = manual
            out.append(row)
    out.sort(key=lambda r: -r["score"])
    return {"results": out}


class OverrideReq(BaseModel):
    path: str
    pose: dict


@app.post("/api/override")
def set_override(req: OverrideReq):
    """Remember a hand-corrected pose for one photo (e.g. 'it is actually looking more to the left')."""
    path = allow(req.path)
    pose = {k: float(v) for k, v in req.pose.items() if k in POSE_KEYS and v is not None}
    store.set_override(path, pose)
    return {"ok": True, "pose": pose}


@app.delete("/api/override")
def clear_override(path: str):
    store.clear_override(allow(path))
    return {"ok": True}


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



def _model_roots():
    return localmodels.default_roots(cfg["models"]["roots"])


@app.get("/api/local-models")
def local_models():
    d = localmodels.cached()
    d["roots_used"] = _model_roots()
    return d


class ScanReq(BaseModel):
    roots: list[str] = []


@app.post("/api/local-models/scan")
def local_models_scan(req: ScanReq):
    roots = req.roots or _model_roots()
    if not roots:
        raise HTTPException(400, "No drives to scan. Type a folder such as L:\\ in the box, or set [models] roots in config.local.toml.")
    return {"started": localmodels.start_scan(roots), "roots": roots}


def prepare_vlm(v: dict):
    """Return (client | None, note). Starts Ollama / llama-server on demand for models found on disk."""
    src = v.get("source", "ollama")
    if src == "gguf":
        exe = cfg["models"].get("llama_server") or next(
            (m["path"] for m in localmodels.cached()["models"] if m["kind"] == "llama-server"), "")
        if not exe:
            return None, "llama-server.exe not found. Put its path in config.local.toml ([models] llama_server)."
        err = llama.ensure(exe, v.get("gguf", ""), v.get("mmproj", ""))
        return (None, err) if err else (VLM(llama.base_url(), "local", "openai"), "")
    err = localmodels.ensure_ollama(v.get("store"), cfg["vlm"]["base_url"])
    if err:
        return None, err
    client = vlm_client(v.get("model"))
    if v.get("model") and v["model"] not in client.models():
        hint = f" Quit Ollama (system tray) and start Pose Finder again so it uses {v['store']}." if v.get("store") else ""
        return None, f"Ollama is running but does not have {v['model']}.{hint}"
    return client, ""


class PrepReq(BaseModel):
    vlm: dict


@app.post("/api/vlm/prepare")
def vlm_prepare(req: PrepReq):
    client, note = prepare_vlm(req.vlm)
    return {"ok": client is not None, "note": note}


@app.post("/api/pick-folder")
def pick_folder():
    """Native folder dialog on the machine running the app (the user's PC)."""
    code = ("import tkinter as t\nfrom tkinter import filedialog as f\nr=t.Tk();r.withdraw();r.attributes('-topmost',True)\n"
            "print(f.askdirectory(title='Choose a photo folder'))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        raise HTTPException(501, "Folder dialog is not available; type the folder path instead.")
    if out.returncode != 0:
        raise HTTPException(501, "Folder dialog is not available; type the folder path instead.")
    return {"folder": out.stdout.strip().replace("/", os.sep) if out.stdout.strip() else ""}


@app.post("/api/open")
def open_default(req: PathReq):
    """Open an image in the system's default app (Photoshop if that is your default for the file type)."""
    p = allow(req.path)
    if sys.platform == "win32":
        os.startfile(p)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])
    return {"ok": True}


app.mount("/", StaticFiles(directory=str(ROOT / "posefinder" / "web"), html=True), name="web")


def main():
    host, port = cfg["server"]["host"], cfg["server"]["port"]
    if "--no-browser" not in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
