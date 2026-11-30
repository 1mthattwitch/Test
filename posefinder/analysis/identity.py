"""Optional same-person filter using InsightFace (ArcFace). pip install insightface onnxruntime.
Embeddings are computed lazily for the shortlist only, never at index time."""
import numpy as np

_app = None
_root = None  # folder holding models/buffalo_l (e.g. found on the user's drive); None = default download location


def set_root(path):
    global _root, _app
    if path != _root:
        _root, _app = path, None


def available() -> tuple[bool, str]:
    try:
        import insightface  # noqa: F401
        import onnxruntime  # noqa: F401
        return True, ""
    except ImportError:
        return False, "pip install insightface onnxruntime (enables the same-person filter)"


def _get():
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis

        _app = FaceAnalysis(name="buffalo_l", root=_root or str(__import__("posefinder.paths", fromlist=["MODELS"]).MODELS),
                            providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
        _app.prepare(ctx_id=-1, det_size=(640, 640))
    return _app


def embed_largest(rgb: np.ndarray):
    faces = _get().get(rgb[:, :, ::-1])  # insightface expects BGR
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.normed_embedding


def similarity(a, b) -> float:
    return float(np.dot(a, b))
