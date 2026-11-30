"""Build dist/PoseFinder-windows.zip: app + .git (so run.bat can update from GitHub) + bundled MediaPipe models.

The zip's git repo is a fresh clone of local `main` whose origin is the GitHub URL, so it holds no credentials
and no stray local branches.  Usage: python scripts/build_zip.py [--remote https://github.com/OWNER/REPO]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".venv", "__pycache__", "cache", "data", "exports", "logs", "dist", ".pytest_cache", "models"}


def git(*a, cwd=ROOT):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default=None)
    a = ap.parse_args()
    remote = a.remote or git("remote", "get-url", "origin")
    if "@" in remote.split("//", 1)[-1].split("/", 1)[0]:
        sys.exit("Refusing to bake a URL containing credentials into the zip.")
    if git("status", "--porcelain"):
        sys.exit("Commit your changes first: the zip is built from the committed `main`.")
    models = ROOT / "models"
    need = ["face_landmarker.task", "pose_landmarker_full.task"]
    missing = [m for m in need if not (models / m).exists()]
    if missing:
        sys.exit(f"Missing models {missing}: run  python -m posefinder.analysis.models  first.")
    out_dir = ROOT / "dist"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "PoseFinder-windows.zip"
    with tempfile.TemporaryDirectory() as td:
        clone = Path(td) / "PoseFinder"
        git("clone", "-q", "--no-hardlinks", "-b", "main", str(ROOT), str(clone))
        git("remote", "set-url", "origin", remote, cwd=clone)
        git("config", "core.autocrlf", "false", cwd=clone)
        if out.exists():
            out.unlink()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for dirpath, dirs, files in os.walk(clone):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for f in files:
                    p = Path(dirpath) / f
                    z.write(p, Path("PoseFinder") / p.relative_to(clone))
            for m in need:
                z.write(models / m, f"PoseFinder/models/{m}")
        head = git("rev-parse", "--short", "HEAD", cwd=clone)
    print(f"Built {out} ({out.stat().st_size / 2**20:.1f} MB) from main@{head}, origin={remote}")


if __name__ == "__main__":
    main()
