"""Launcher logic against a local bare git repo standing in for GitHub."""
import importlib.util
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("bootstrap", Path(__file__).resolve().parent.parent / "scripts" / "bootstrap.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(cwd)})


@pytest.fixture()
def world(tmp_path, monkeypatch):
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    dev = tmp_path / "dev"
    git(tmp_path, "clone", "-q", str(origin), str(dev))
    git(dev, "checkout", "-q", "-b", "main")
    (dev / "requirements.txt").write_text("numpy\n")
    (dev / "app.txt").write_text("v1\n")
    (dev / ".gitignore").write_text("config.local.toml\ndata/\n")
    git(dev, "add", "-A"); git(dev, "commit", "-q", "-m", "v1"); git(dev, "push", "-q", "origin", "main")
    user = tmp_path / "user"
    git(tmp_path, "clone", "-q", "-b", "main", str(origin), str(user))
    monkeypatch.setattr(bs, "ROOT", user)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t"); monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@t")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t"); monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@t")
    return dev, user, origin


def publish(dev, text, req=None):
    (dev / "app.txt").write_text(text)
    if req:
        (dev / "requirements.txt").write_text(req)
    git(dev, "add", "-A"); git(dev, "commit", "-q", "-m", text.strip()); git(dev, "push", "-q", "origin", "main")


def test_update_pulls_new_commit_and_keeps_user_files(world):
    dev, user, _ = world
    (user / "config.local.toml").write_text("secret=1\n")
    (user / "data").mkdir(); (user / "data" / "index.sqlite").write_text("db")
    assert bs.update("main") == "up to date"
    publish(dev, "v2\n")
    assert bs.update("main") == "updated (1 new change)"
    assert (user / "app.txt").read_text() == "v2\n"
    assert (user / "config.local.toml").read_text() == "secret=1\n"
    assert (user / "data" / "index.sqlite").read_text() == "db"
    publish(dev, "v3\n"); publish(dev, "v4\n")
    assert "2 new changes" in bs.update("main")


def test_update_survives_offline_and_bad_remote(world):
    dev, user, origin = world
    git(user, "remote", "set-url", "origin", str(origin) + "-gone")
    msg = bs.update("main")
    assert "could not reach GitHub" in msg and "running the installed version" in msg
    assert (user / "app.txt").read_text() == "v1\n"


def test_update_with_local_edits_does_not_destroy_them(world):
    dev, user, _ = world
    (user / "app.txt").write_text("my local edit\n")
    publish(dev, "v2\n")
    msg = bs.update("main")
    assert "not applied" in msg and "safe" in msg
    assert (user / "app.txt").read_text() == "my local edit\n"


def test_update_without_git_or_checkout(world, monkeypatch, tmp_path):
    dev, user, _ = world
    monkeypatch.setattr(bs.shutil, "which", lambda *_: None)
    assert "Git is not installed" in bs.update("main")
    monkeypatch.undo()
    monkeypatch.setattr(bs, "ROOT", tmp_path / "plain")
    (tmp_path / "plain").mkdir()
    assert "not a git checkout" in bs.update("main")


def test_requirements_hash_triggers_reinstall(world, monkeypatch):
    dev, user, _ = world
    calls = []
    monkeypatch.setattr(bs, "VENV", user / ".venv")
    monkeypatch.setattr(bs, "STAMP", user / ".venv" / ".requirements.sha256")
    (user / ".venv" / "bin").mkdir(parents=True)
    (user / ".venv" / "Scripts").mkdir(parents=True)
    for p in ("bin/python", "Scripts/python.exe"):
        (user / ".venv" / p).write_text("")
    monkeypatch.setattr(bs.subprocess, "check_call", lambda cmd, **k: calls.append(cmd))
    bs.ensure_env()
    assert sum("-r" in c for c in calls) == 1           # first run installs
    bs.ensure_env()
    assert sum("-r" in c for c in calls) == 1           # unchanged: skipped
    publish(dev, "v2\n", req="numpy\nnewdep\n")
    bs.update("main")
    bs.ensure_env()
    assert sum("-r" in c for c in calls) == 2           # requirements changed: reinstalled


def test_already_running_detection():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200 if self.path == "/api/status" else 404); self.end_headers(); self.wfile.write(b"{}")
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port
    assert bs.port_in_use("127.0.0.1", port) and bs.already_running("127.0.0.1", port)
    srv.shutdown(); srv.server_close()
    assert not bs.already_running("127.0.0.1", port)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1)   # something else on the port
    assert bs.port_in_use("127.0.0.1", s.getsockname()[1]) and not bs.already_running("127.0.0.1", s.getsockname()[1])
    s.close()


def test_old_python_rejected(monkeypatch):
    monkeypatch.setattr(bs.sys, "version_info", (3, 8, 0))
    assert bs.main(["--no-update", "--no-launch"]) == 2
