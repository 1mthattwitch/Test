"""Synthetic ground truth for head pose.

Takes a (near-)frontal photo, lifts its 478 MediaPipe landmarks to 3D, rotates that textured mesh by KNOWN
yaw/pitch (about the head centre), re-renders it with perspective and returns the image.  Feeding the result back
through the detector checks that signs and sizes of our angles match the rotation that was applied.

Convention matches the app: yaw > 0 = nose turns toward image right, pitch > 0 = looking up.
Caveat: depth comes from the same landmark model, so this tests sign/scale consistency, not absolute truth.
"""
import math

import cv2
import numpy as np


def lift(landmarks, w, h):
    """Landmarks -> (N,3) array: x_c, up, f (forward toward camera), all in pixels relative to the head centre."""
    x = np.array([p.x * w for p in landmarks]); y = np.array([p.y * h for p in landmarks])
    f = -np.array([p.z * w for p in landmarks])   # MediaPipe z is smaller for points closer to the camera
    cx, cy, cf = x.mean(), y.mean(), f.mean()
    return np.stack([x - cx, -(y - cy), f - cf], 1), (cx, cy)


def rotate(P, yaw_deg, pitch_deg):
    a, b = math.radians(yaw_deg), math.radians(pitch_deg)
    x, u, f = P[:, 0], P[:, 1], P[:, 2]
    x, f = x * math.cos(a) + f * math.sin(a), -x * math.sin(a) + f * math.cos(a)       # yaw
    u, f = u * math.cos(b) + f * math.sin(b), -u * math.sin(b) + f * math.cos(b)       # pitch
    return np.stack([x, u, f], 1)


def render(img, landmarks, yaw, pitch, shift=(0.0, 0.0), cam_dist=3.0, bg=(120, 120, 120)):
    """Render `img` with its face rotated by (yaw, pitch) degrees. `shift` moves the head (fraction of width/height)."""
    h, w = img.shape[:2]
    P0, (cx, cy) = lift(landmarks, w, h)
    src = np.stack([P0[:, 0] + cx, -P0[:, 1] + cy], 1).astype(np.float32)
    P = rotate(P0, yaw, pitch)
    D = cam_dist * w
    s = D / (D - P[:, 2])
    dst = np.stack([cx + shift[0] * w + P[:, 0] * s, cy + shift[1] * h - P[:, 1] * s], 1).astype(np.float32)
    tris = cv2.Subdiv2D((-w, -h, 3 * w, 3 * h))
    for p in src:
        tris.insert((float(p[0]), float(p[1])))
    index = {(round(float(p[0]), 2), round(float(p[1]), 2)): i for i, p in enumerate(src)}
    out = np.full_like(img, bg)
    # background = original, so the face does not float on grey: blur-free simple version keeps the surroundings
    out = cv2.warpAffine(img, np.float32([[1, 0, shift[0] * w], [0, 1, shift[1] * h]]), (w, h), borderValue=bg)
    todo = []
    for t in tris.getTriangleList():
        pts = [(round(float(t[i]), 2), round(float(t[i + 1]), 2)) for i in (0, 2, 4)]
        ids = [index.get(p) for p in pts]
        if None in ids:
            continue
        d = dst[ids]
        area = (d[1, 0] - d[0, 0]) * (d[2, 1] - d[0, 1]) - (d[2, 0] - d[0, 0]) * (d[1, 1] - d[0, 1])
        if abs(area) < 0.5:
            continue
        todo.append((P[ids, 2].mean(), ids))
    todo.sort(key=lambda z: z[0])  # far (small f) first, near last
    for _, ids in todo:
        s_t, d_t = src[ids], dst[ids]
        x0, y0, bw, bh = cv2.boundingRect(np.round(d_t).astype(np.int32))
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x0 + bw + 2, w), min(y0 + bh + 2, h)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        # warp only the triangle's bounding box (full-frame warps per triangle are far too slow)
        M = cv2.getAffineTransform(s_t, d_t - np.float32([x0, y0]))
        roi = (x1 - x0, y1 - y0)
        warped = cv2.warpAffine(img, M, roi, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((roi[1], roi[0]), np.uint8)
        cv2.fillConvexPoly(mask, np.round(d_t - np.float32([x0, y0])).astype(np.int32), 255)
        view = out[y0:y1, x0:x1]
        view[mask > 0] = warped[mask > 0]
    return out
