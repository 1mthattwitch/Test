"""SQLite cache of per-image features, keyed by (path, mtime, size)."""
import json
import os
import sqlite3
import threading

from ..analysis.features import ANALYSIS_VERSION, PhotoFeatures
from ..paths import DATA


class Store:
    def __init__(self, db_path=None):
        self.db = sqlite3.connect(str(db_path or DATA / "index.sqlite"), check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript(
            """CREATE TABLE IF NOT EXISTS images(
                 path TEXT PRIMARY KEY, mtime REAL, size INTEGER, features TEXT, caption TEXT);
               CREATE TABLE IF NOT EXISTS overrides(path TEXT PRIMARY KEY, pose TEXT);
               CREATE TABLE IF NOT EXISTS recipes(path TEXT PRIMARY KEY, recipe TEXT);
               CREATE TABLE IF NOT EXISTS captions(
                 path TEXT, model TEXT, text TEXT, PRIMARY KEY(path, model));"""
        )

    def get(self, path, mtime, size):
        with self.lock:
            row = self.db.execute("SELECT mtime,size,features FROM images WHERE path=?", (path,)).fetchone()
        if row and abs(row[0] - mtime) < 1e-6 and row[1] == size and row[2]:
            return PhotoFeatures.from_dict(json.loads(row[2]))
        return None

    def put(self, path, mtime, size, feats: PhotoFeatures | None):
        blob = json.dumps(feats.to_dict()) if feats else json.dumps({"width": 0, "height": 0, "faces": [], "body": None, "version": ANALYSIS_VERSION})
        with self.lock:
            self.db.execute("REPLACE INTO images(path,mtime,size,features) VALUES(?,?,?,?)", (path, mtime, size, blob))
            self.db.commit()

    def under(self, folder: str):
        """All cached (path, features) under a folder prefix."""
        prefix = folder.rstrip("/\\") + os.sep
        # range scan on the exact prefix: '_' and '%' in folder names must not act as wildcards,
        # and /pics must not match /pics2.
        hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
        with self.lock:
            rows = self.db.execute(
                "SELECT path,features FROM images WHERE path >= ? AND path < ?", (prefix, hi)).fetchall()
        for p, f in rows:
            feats = PhotoFeatures.from_dict(json.loads(f)) if f else None
            if feats is not None:   # None = analysed by an older estimator; counts as "not indexed"
                yield p, feats

    def get_caption(self, path, model):
        with self.lock:
            r = self.db.execute("SELECT text FROM captions WHERE path=? AND model=?", (path, model)).fetchone()
        return r[0] if r else None

    def put_caption(self, path, model, text):
        with self.lock:
            self.db.execute("REPLACE INTO captions VALUES(?,?,?)", (path, model, text))
            self.db.commit()

    def get_override(self, path):
        with self.lock:
            r = self.db.execute("SELECT pose FROM overrides WHERE path=?", (path,)).fetchone()
        return json.loads(r[0]) if r else None

    def set_override(self, path, pose):
        with self.lock:
            self.db.execute("REPLACE INTO overrides VALUES(?,?)", (path, json.dumps(pose)))
            self.db.commit()

    def clear_override(self, path):
        with self.lock:
            self.db.execute("DELETE FROM overrides WHERE path=?", (path,))
            self.db.commit()

    def get_recipe(self, path):
        with self.lock:
            r = self.db.execute("SELECT recipe FROM recipes WHERE path=?", (path,)).fetchone()
        return json.loads(r[0]) if r else None

    def set_recipe(self, path, recipe):
        with self.lock:
            self.db.execute("REPLACE INTO recipes VALUES(?,?)", (path, json.dumps(recipe)))
            self.db.commit()

    def clear_recipe(self, path):
        with self.lock:
            self.db.execute("DELETE FROM recipes WHERE path=?", (path,))
            self.db.commit()
