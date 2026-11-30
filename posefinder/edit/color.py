"""Colour tools: Reinhard colour transfer (match a photo's look to the reference) and basic tonal adjustments."""
import cv2
import numpy as np


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def region_stats(rgb: np.ndarray, box=None):
    """Mean/std of L, a, b over a (x, y, w, h) box in pixel coordinates (whole image when None / empty)."""
    h, w = rgb.shape[:2]
    if box is not None:
        x, y, bw, bh = [int(round(v)) for v in box]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            rgb = rgb[y0:y1, x0:x1]
    lab = _lab(rgb).reshape(-1, 3)
    return lab.mean(0), lab.std(0) + 1e-6


def transfer(img_rgb: np.ndarray, src_stats, ref_stats, strength: float = 1.0) -> np.ndarray:
    """Move the image's Lab statistics (measured on `src_stats`) toward `ref_stats`. strength 0..1."""
    if strength <= 0:
        return img_rgb
    (sm, ss), (rm, rs) = src_stats, ref_stats
    ratio = np.clip(rs / ss, 0.6, 1.6)           # never stretch contrast wildly
    lab = _lab(img_rgb)
    out = (lab - sm) * ratio + rm
    out = lab * (1 - strength) + out * strength
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    rgb = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def adjust(img_rgb: np.ndarray, a: dict) -> np.ndarray:
    """Exposure (EV), contrast, saturation, warmth, tint, highlights, shadows (-100..100), sharpen (0..100)."""
    keys = ("exposure", "contrast", "saturation", "warmth", "tint", "highlights", "shadows", "sharpen")
    if not any(a.get(k) for k in keys):
        return img_rgb
    x = img_rgb.astype(np.float32) / 255.0
    ev = float(a.get("exposure", 0) or 0)
    if ev:
        x = x * (2.0 ** ev)
    sh, hi = float(a.get("shadows", 0) or 0) / 100.0, float(a.get("highlights", 0) or 0) / 100.0
    if sh or hi:
        lum = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
        lift = sh * 0.5 * (1 - lum) ** 2 * (1 - lum)          # shadows: strongest in dark areas
        gain = hi * 0.5 * lum ** 3                              # highlights: strongest in bright areas (negative = recover)
        x = x + lift + gain
    c = float(a.get("contrast", 0) or 0) / 100.0
    if c:
        x = (x - 0.5) * (1 + c) + 0.5
    w, t = float(a.get("warmth", 0) or 0) / 100.0, float(a.get("tint", 0) or 0) / 100.0
    if w or t:
        x[..., 0] += 0.10 * w; x[..., 2] -= 0.10 * w          # warmth: red up / blue down
        x[..., 1] -= 0.06 * t; x[..., 0] += 0.03 * t; x[..., 2] += 0.03 * t   # tint: + = magenta
    s = float(a.get("saturation", 0) or 0) / 100.0
    if s:
        g = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
        x = g + (x - g) * (1 + s)
    x = np.clip(x, 0, 1)
    sharp = float(a.get("sharpen", 0) or 0) / 100.0
    if sharp:
        blur = cv2.GaussianBlur(x, (0, 0), 1.2)
        x = np.clip(x + (x - blur) * (sharp * 1.5), 0, 1)
    return (x * 255.0 + 0.5).astype(np.uint8)
