"""Recursive folder scan with threaded analysis, progress reporting and cancellation."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..analysis.detector import get_detector, load_image
from .store import Store

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def list_images(folder: str):
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in EXTS:
                yield os.path.join(root, f)


def analyze_file(path: str, store: Store, force=False):
    st = os.stat(path)
    if not force:
        cached = store.get(path, st.st_mtime, st.st_size)
        if cached is not None:
            return cached
    try:
        feats = get_detector().analyze(load_image(path))
    except Exception:
        feats = None  # unreadable file: cached as "no faces" so we don't retry every time
    store.put(path, st.st_mtime, st.st_size, feats)
    return feats


@dataclass
class Job:
    total: int = 0
    done: int = 0
    running: bool = True
    cancelled: bool = False
    error: str | None = None
    folders: list = field(default_factory=list)


class Scanner:
    def __init__(self, store: Store, workers=3):
        self.store, self.workers = store, workers
        self.job: Job | None = None

    def start(self, folders):
        if self.job and self.job.running:
            return self.job
        job = self.job = Job(folders=list(folders))
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def cancel(self):
        if self.job:
            self.job.cancelled = True

    def _run(self, job: Job):
        try:
            paths = [p for f in job.folders for p in list_images(f)]
            job.total = len(paths)
            with ThreadPoolExecutor(self.workers) as ex:
                def one(p):
                    if job.cancelled:
                        return
                    analyze_file(p, self.store)
                    job.done += 1
                list(ex.map(one, paths))
        except Exception as e:  # noqa: BLE001
            job.error = str(e)
        finally:
            job.running = False
