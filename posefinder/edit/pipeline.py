"""Non-destructive photo adjustment: a small JSON "recipe" is turned into ONE affine warp + colour operations.

Recipe (all keys optional):
  flip: bool                       mirror horizontally
  rotate: float                    degrees CLOCKWISE (positive), the same sign as the cards' "rotate N deg" hint
  fill: "crop" | "edge" | "blur"   what to do with the empty corners after rotating (crop = zoom in just enough)
  crop: {aspect: "original"|"1:1"|"4:5"|"9:16"|"16:9"|"3:2"|"w:h", zoom: >=1, cx: 0..1, cy: 0..1, head_pct: 10..90}
  align: {M: 3x3 list, canvas: [w, h]}     set by auto-match: places the face where it sits in the reference
  nudge: {dx, dy, scale, rot}               fine adjustment of the alignment
  color_match: {strength: 0..1}             Reinhard transfer toward the reference (needs a reference)
  adjust: {exposure, contrast, saturation, warmth, tint, highlights, shadows, sharpen}
  avatar: "circle"                          round profile picture with transparent corners (PNG)
  output: {size: long side px | null, upscale: 1|2|4, format: png|jpg|webp, quality: 1..100}
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import color, match

ASPECTS = {"1:1": 1.0, "4:5": 0.8, "9:16": 9 / 16, "16:9": 16 / 9, "3:2": 1.5, "2:3": 2 / 3, "5:4": 1.25, "4:3": 4 / 3}


def load_rgb(path: str) -> np.ndarray:
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:  # noqa: BLE001
        pass
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def parse_aspect(a, W, H):
    if not a or a in ("original", "free"):
        return W / H
    if a in ASPECTS:
        return ASPECTS[a]
    try:
        w, h = a.split(":")
        return float(w) / float(h)
    except Exception:  # noqa: BLE001
        return W / H


def _rot_about_center(W, H, cw_deg, scale=1.0):
    A = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), -cw_deg, scale)     # OpenCV positive angle = counter-clockwise
    return np.vstack([A, [0, 0, 1.0]])


def crop_scale_for_rotation(W, H, deg):
    """Zoom that keeps a rotated image covering its whole canvas (no empty corners)."""
    t = math.radians(abs(deg))
    return math.cos(t) + math.sin(t) * max(W / H, H / W)


def build_matrix(recipe: dict, W: int, H: int, face: dict | None = None):
    """Return (3x3 source->output matrix, (out_w, out_h), info dict)."""
    out = recipe.get("output") or {}
    info = {}
    al = recipe.get("align")
    if al and al.get("M") is not None:
        cw, ch = al["canvas"]
        M = np.array(al["M"], float).reshape(3, 3)
        n = recipe.get("nudge") or {}
        if any(n.get(k) for k in ("dx", "dy", "rot")) or (n.get("scale") not in (None, 1, 1.0)):
            M = match.nudge_matrix((cw, ch), n.get("dx", 0) or 0, n.get("dy", 0) or 0, n.get("scale", 1) or 1, n.get("rot", 0) or 0) @ M
        w, h = float(cw), float(ch)
    else:
        flip = match.flip_matrix(W) if recipe.get("flip") else np.eye(3)
        deg = float(recipe.get("rotate", 0) or 0)
        fill = recipe.get("fill", "crop")
        R = _rot_about_center(W, H, deg, crop_scale_for_rotation(W, H, deg) if (fill == "crop" and deg) else 1.0)
        base = R @ flip
        c = recipe.get("crop") or {}
        a = parse_aspect(c.get("aspect"), W, H)
        w, h = (W, W / a) if a >= W / H else (H * a, H)
        zoom = max(1.0, float(c.get("zoom", 1) or 1))
        cx, cy = float(c.get("cx", 0.5)), float(c.get("cy", 0.5))
        if c.get("head_pct") and face and face.get("bbox"):
            # frame so the head's height is head_pct % of the frame: centre the face, a little above middle
            fx, fy = (base @ np.array([face["bbox"][0] + face["bbox"][2] / 2, face["bbox"][1] + face["bbox"][3] / 2, 1.0]))[:2]
            sc = math.hypot(*(base[:2, :2] @ np.array([1.0, 0.0])))
            need_h = face["bbox"][3] * sc / (float(c["head_pct"]) / 100.0)
            zoom = min(8.0, max(1.0, h / need_h))
            w, h = w / zoom, h / zoom
            x0, y0 = fx - w / 2, fy - 0.46 * h
            x0, y0 = min(max(0.0, x0), W - w), min(max(0.0, y0), H - h)
            info["face_framed"] = True
        else:
            w, h = w / zoom, h / zoom
            x0, y0 = (W - w) * min(max(cx, 0), 1), (H - h) * min(max(cy, 0), 1)
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ base
    # output size: exact long side, or an integer upscale of the native crop
    size = out.get("size")
    k = (float(size) / max(w, h)) if size else float(out.get("upscale", 1) or 1)
    S = np.diag([k, k, 1.0])
    return S @ M, (max(1, int(round(w * k))), max(1, int(round(h * k)))), info


def _warp(src: np.ndarray, M: np.ndarray, size, fill: str):
    ow, oh = size
    det = abs(np.linalg.det(M[:2, :2])) ** 0.5               # overall scale of the warp
    f = 1.0
    if det < 0.6:                                             # big downscale: pre-shrink with area averaging (no aliasing)
        f = max(det * 2.0, 0.05)
        src = cv2.resize(src, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        M = M @ np.diag([1 / f, 1 / f, 1.0])
    flags = cv2.INTER_CUBIC if det > 1.0 else cv2.INTER_LINEAR
    if fill == "blur":
        cover = max(ow / src.shape[1], oh / src.shape[0])
        bg = cv2.resize(src, None, fx=cover, fy=cover, interpolation=cv2.INTER_AREA)
        y0, x0 = (bg.shape[0] - oh) // 2, (bg.shape[1] - ow) // 2
        bg = cv2.GaussianBlur(bg[max(0, y0):max(0, y0) + oh, max(0, x0):max(0, x0) + ow], (0, 0), max(ow, oh) / 35.0)
        bg = cv2.resize(bg, (ow, oh))
        fg = cv2.warpAffine(src, M[:2], (ow, oh), flags=flags, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpAffine(np.full(src.shape[:2], 255, np.uint8), M[:2], (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)[..., None].astype(np.float32) / 255.0
        return (fg * mask + bg * (1 - mask)).astype(np.uint8)
    return cv2.warpAffine(src, M[:2], (ow, oh), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def render(src: np.ndarray, recipe: dict, face: dict | None = None, ref: dict | None = None, max_side: int | None = None):
    """Apply the recipe. `face`: {bbox, eyes}; `ref`: {rgb, bbox} of the reference photo for colour matching.
    `max_side` caps the output (used for previews). Returns an RGB or RGBA uint8 array."""
    H, W = src.shape[:2]
    recipe = dict(recipe or {})
    if max_side:
        out = dict(recipe.get("output") or {})
        M0, (ow, oh), _ = build_matrix({**recipe, "output": {}}, W, H, face)
        out["size"] = min(float(max_side), max(ow, oh)); out["upscale"] = 1
        recipe["output"] = out
    M, size, info = build_matrix(recipe, W, H, face)
    img = _warp(src, M, size, "blur" if recipe.get("fill") == "blur" else "edge")
    cm = recipe.get("color_match") or {}
    if ref is not None and float(cm.get("strength", 0) or 0) > 0:
        src_box = None
        if face and face.get("bbox"):
            x, y, bw, bh = face["bbox"]
            pts = match.apply(M, [(x, y), (x + bw, y + bh)])
            src_box = (min(p[0] for p in pts), min(p[1] for p in pts), abs(pts[1][0] - pts[0][0]), abs(pts[1][1] - pts[0][1]))
        grow = lambda b: None if b is None else (b[0] - b[2] * 0.1, b[1] - b[3] * 0.1, b[2] * 1.2, b[3] * 1.2)
        img = color.transfer(img, color.region_stats(img, grow(src_box)), color.region_stats(ref["rgb"], grow(ref.get("bbox"))), float(cm["strength"]))
    img = color.adjust(img, recipe.get("adjust") or {})
    if recipe.get("avatar") == "circle":
        h, w = img.shape[:2]
        d = min(h, w)
        y0, x0 = (h - d) // 2, (w - d) // 2
        sq = img[y0:y0 + d, x0:x0 + d]
        yy, xx = np.mgrid[0:d, 0:d]
        alpha = ((((xx + 0.5 - d / 2) ** 2 + (yy + 0.5 - d / 2) ** 2) ** 0.5) <= d / 2).astype(np.uint8) * 255
        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)
        return np.dstack([sq, alpha])
    return img


def save(img: np.ndarray, path: str, fmt: str = "png", quality: int = 95):
    im = Image.fromarray(img)
    fmt = fmt.lower()
    if fmt in ("jpg", "jpeg"):
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); im = bg
        im.save(path, "JPEG", quality=int(quality), subsampling=0, optimize=True)
    elif fmt == "webp":
        im.save(path, "WEBP", quality=int(quality))
    else:
        im.save(path, "PNG", optimize=True)
