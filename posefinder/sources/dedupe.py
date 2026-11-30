"""Drop the same photo found by several engines: difference hash + Hamming distance (of 64 bits), keeping the largest copy.
Different photos of the same person differ by 15+ bits; the same photo at another size / JPEG quality by 0-4."""
from PIL import Image, ImageOps


def dhash(path: str, size: int = 8) -> int | None:
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size), Image.LANCZOS)
            px = list(im.tobytes())
    except Exception:  # noqa: BLE001
        return None
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = (bits << 1) | (px[row * (size + 1) + col] > px[row * (size + 1) + col + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def pixels(path: str) -> int:
    try:
        with Image.open(path) as im:
            return im.width * im.height
    except Exception:  # noqa: BLE001
        return 0


def dedupe(paths: list[str], max_distance: int = 6) -> list[str]:
    """Return paths with near-identical images removed (largest resolution wins, order otherwise preserved)."""
    kept: list[tuple[str, int | None]] = []
    for p in paths:
        h = dhash(p)
        dup = next((i for i, (_, kh) in enumerate(kept) if h is not None and kh is not None and hamming(h, kh) <= max_distance), None)
        if dup is None:
            kept.append((p, h))
        elif pixels(p) > pixels(kept[dup][0]):
            kept[dup] = (p, h)
    return [p for p, _ in kept]
