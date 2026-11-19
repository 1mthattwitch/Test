"""One-time model download. After this everything runs offline."""
import urllib.request

from ..paths import MODELS

URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
}


def ensure_models() -> None:
    for name, url in URLS.items():
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        print(f"Downloading {name} (one time only)...")
        urllib.request.urlretrieve(url, dest)


def path(name: str) -> str:
    ensure_models()
    return str(MODELS / name)


if __name__ == "__main__":
    ensure_models()
    print("Models ready.")
