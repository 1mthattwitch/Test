"""MediaPipe-based head pose, gaze and body orientation. Fully offline once models exist."""
import math
import threading

import cv2
import numpy as np

from . import models
from .features import Body, Face, PhotoFeatures
from .geometry import coarse_yaw_from_pose, euler_from_matrix, yaw_from_landmarks

MAX_SIDE = 1280

# Face mesh indices (MediaPipe 478-point mesh with iris)
R_EYE = (33, 133, 159, 145, 468)   # outer, inner, upper, lower, iris centre (person's right eye)
L_EYE = (263, 362, 386, 374, 473)  # outer, inner, upper, lower, iris centre (person's left eye)
GAZE_H_DEG = 35.0  # approx. eye-in-socket range
GAZE_V_DEG = 25.0


def load_image(path_or_bytes):
    """Return RGB uint8 array (EXIF-rotated)."""
    from PIL import Image, ImageOps

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:
        pass
    import io

    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    img = Image.open(src)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img)


class Detector:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self._lock = threading.Lock()
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=models.path("face_landmarker.task")),
                num_faces=6,
                output_facial_transformation_matrixes=True,
                min_face_detection_confidence=0.4,
            )
        )
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=models.path("pose_landmarker_full.task")),
                num_poses=1,
            )
        )

    def analyze(self, rgb: np.ndarray) -> PhotoFeatures:
        h0, w0 = rgb.shape[:2]
        scale = min(1.0, MAX_SIDE / max(h0, w0))
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        h, w = small.shape[:2]
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        with self._lock:
            fres = self.face.detect(mp_img)
            pres = self.pose.detect(mp_img)

        faces = self._extract_faces(fres, small, 0, 0, scale)
        if not faces:
            faces = self._tiled_faces(small, scale)
        if not faces and pres.pose_landmarks:
            f = self._profile_face(pres.pose_landmarks[0], w, h, scale)
            if f:
                faces = [f]
        faces.sort(key=lambda f: -f.face_px)

        body = None
        if pres.pose_landmarks and pres.pose_world_landmarks:
            lm, wm = pres.pose_landmarks[0], pres.pose_world_landmarks[0]
            # a = shoulder on the image-left, b = shoulder on the image-right (landmark ids swap when the back is to camera)
            ia, ib = (11, 12) if lm[11].x <= lm[12].x else (12, 11)
            la, lb, wa, wb = lm[ia], lm[ib], wm[ia], wm[ib]
            vis = min(la.visibility, lb.visibility)
            # Torso turned toward image right <=> the image-right shoulder is farther from the camera (larger z).
            byaw = math.degrees(math.atan2(wb.z - wa.z, abs(wb.x - wa.x) + 1e-6))
            # Clockwise tilt on screen (image-right shoulder lower) is positive, like head roll.
            broll = math.degrees(math.atan2((lb.y - la.y) * h, (lb.x - la.x) * w + 1e-6))
            body = Body(yaw=byaw, roll=broll, visible=float(vis))
        return PhotoFeatures(width=w0, height=h0, faces=faces, body=body)


    def _extract_faces(self, fres, img, ox, oy, scale):
        """Convert a FaceLandmarker result on `img` (a crop starting at ox,oy of the working image) to Face objects
        in original-image pixel coordinates."""
        h, w = img.shape[:2]
        faces = []
        for i, lm in enumerate(fres.face_landmarks):
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm])
            yaw_m, pitch, roll = euler_from_matrix(fres.facial_transformation_matrixes[i])
            # MediaPipe's matrix under-reports yaw on turned faces; use the depth-free landmark geometry instead.
            yaw = yaw_from_landmarks(pts[1][:2], pts[33][:2], pts[263][:2])
            gh, gv = self._eye_offset(pts)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            crop = cv2.cvtColor(img[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)], cv2.COLOR_RGB2GRAY)
            blur = float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size else 0.0
            faces.append(
                Face(
                    yaw=yaw, pitch=pitch, roll=roll, yaw_matrix=yaw_m,
                    # gaze = where the eyes point relative to the camera = head turn + eye-in-socket
                    gaze_yaw=yaw + gh * GAZE_H_DEG,
                    gaze_pitch=pitch + gv * GAZE_V_DEG,
                    bbox=[(x0 + ox) / scale, (y0 + oy) / scale, (x1 - x0) / scale, (y1 - y0) / scale],
                    face_px=int((x1 - x0) / scale),
                    blur=blur,
                    reliability=reliability(int((x1 - x0) / scale)),
                    **self._landmarks(pts, ox, oy, scale),
                )
            )
        return faces

    @staticmethod
    def _profile_face(lm, w, h, scale):
        """No face mesh (profile / heavily turned head): estimate yaw from nose + ears of the body pose."""
        nose, el, er = lm[0], lm[7], lm[8]
        yaw = coarse_yaw_from_pose((nose.x * w, nose.y * h, nose.visibility), (el.x * w, el.y * h, el.visibility),
                                   (er.x * w, er.y * h, er.visibility))
        if yaw is None:
            return None
        xs = [p.x * w for p in (nose, el, er) if p.visibility > 0.5]
        ys = [p.y * h for p in (nose, el, er) if p.visibility > 0.5]
        size = max(max(xs) - min(xs), 0.1 * w * 0.5)
        return Face(yaw=yaw, pitch=0.0, roll=0.0, gaze_yaw=yaw, gaze_pitch=0.0,
                    bbox=[(min(xs) - size / 2) / scale, (min(ys) - size / 2) / scale, size * 2 / scale, size * 2 / scale],
                    face_px=int(size * 2 / scale), blur=0.0, approx=True, reliability=0.3)

    @staticmethod
    def _landmarks(pts, ox, oy, scale):
        """Eye centres (iris if available, else eye-corner midpoints), nose tip and mouth centre in original pixels."""
        def pt(p):
            return [float((p[0] + ox) / scale), float((p[1] + oy) / scale)]
        if len(pts) > 473:
            eyes = [pt(pts[468]), pt(pts[473])]
        else:
            eyes = [pt((pts[33] + pts[133]) / 2), pt((pts[263] + pts[362]) / 2)]
        eyes.sort(key=lambda e: e[0])
        return {"eyes": eyes, "nose": pt(pts[1]), "mouth": pt((pts[13] + pts[14]) / 2)}

    def _tiled_faces(self, small, scale):
        """Fallback for group/wide shots where the full-frame pass finds nothing: scan overlapping tiles."""
        h, w = small.shape[:2]
        found = []
        for y0 in (0, h // 3):
            for x0 in (0, w // 3, 2 * w // 3):
                tile = np.ascontiguousarray(small[y0:y0 + 2 * h // 3, x0:x0 + w // 2])
                if min(tile.shape[:2]) < 64:
                    continue
                with self._lock:
                    res = self.face.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=tile))
                found += self._extract_faces(res, tile, x0, y0, scale)
        # drop duplicates from overlapping tiles (keep the larger of two heavily overlapping boxes)
        found.sort(key=lambda f: -f.face_px)
        kept = []
        for f in found:
            if not any(_iou(f.bbox, k.bbox) > 0.3 for k in kept):
                kept.append(f)
        return kept

    @staticmethod
    def _eye_offset(pts):
        """Normalised iris offset: horizontal (+ = toward image right), vertical (+ = up)."""
        hs, vs = [], []
        for outer, inner, up, low, iris in (R_EYE, L_EYE):
            if iris >= len(pts):
                return 0.0, 0.0
            a, b = pts[outer][:2], pts[inner][:2]
            centre = (a + b) / 2
            half_w = np.linalg.norm(a - b) / 2 + 1e-6
            axis = (b - a) / (2 * half_w)  # unit vector outer->inner
            if a[0] > b[0]:
                axis = -axis  # make axis point to image-right
            hs.append(float(np.dot(pts[iris][:2] - centre, axis) / half_w))
            lid_mid_y = (pts[up][1] + pts[low][1]) / 2
            half_h = abs(pts[low][1] - pts[up][1]) / 2 + 1e-6
            vs.append(float((lid_mid_y - pts[iris][1]) / max(half_h, half_w * 0.35)))
        return float(np.clip(np.mean(hs), -1, 1)), float(np.clip(np.mean(vs), -1, 1))



def reliability(face_px: int) -> float:
    """Angles from small faces are noisy: 1.0 at >=200 px wide, falling to 0.3 at <=60 px."""
    return float(min(1.0, max(0.3, (face_px - 60) / 140 * 0.7 + 0.3)))


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


_detector = None
_dlock = threading.Lock()


def get_detector() -> Detector:
    global _detector
    with _dlock:
        if _detector is None:
            _detector = Detector()
        return _detector
