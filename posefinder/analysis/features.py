from dataclasses import asdict, dataclass, field


@dataclass
class Face:
    yaw: float
    pitch: float
    roll: float
    gaze_yaw: float
    gaze_pitch: float
    bbox: list  # x, y, w, h in original image pixels
    face_px: int  # face width in original pixels
    blur: float  # variance of Laplacian of the face crop (higher = sharper)
    embedding: list | None = None
    approx: bool = False  # True when estimated from body-pose landmarks (profile view), not a face mesh


@dataclass
class Body:
    yaw: float  # shoulder-line twist (proxy for torso facing)
    roll: float  # shoulder tilt
    visible: float  # min shoulder visibility 0..1


@dataclass
class PhotoFeatures:
    width: int
    height: int
    faces: list = field(default_factory=list)
    body: Body | None = None

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return PhotoFeatures(
            width=d["width"],
            height=d["height"],
            faces=[Face(**f) for f in d["faces"]],
            body=Body(**d["body"]) if d.get("body") else None,
        )
