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
    assert bs.update("main").startswith("updated (1 new change): v2")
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


def test_local_edits_are_backed_up_then_replaced(world):
    dev, user, _ = world
    (user / "app.txt").write_text("my local edit\n")
    (user / "config.local.toml").write_text("keep=1\n")
    publish(dev, "v2\n")
    msg = bs.update("main")
    assert "saved in logs/backup-" in msg and "1 program file" in msg
    assert (user / "app.txt").read_text() == "v2\n"                           # the update wins
    assert (user / "config.local.toml").read_text() == "keep=1\n"           # user data is never touched
    backup = next((user / "logs").glob("backup-*"))
    assert (backup / "app.txt").read_text() == "my local edit\n" and "app.txt" in (backup / "NOTE.txt").read_text()
    assert bs.LAST["backup"].endswith(backup.name) and bs.LAST["applied"]


def test_summary_lists_new_commits_and_changed_files(world):
    dev, user, _ = world
    publish(dev, "a\n"); publish(dev, "b\n"); publish(dev, "c\n")
    msg = bs.update("main")
    assert "3 new changes" in msg and "c; b; a" in msg
    assert bs.LAST["subjects"] == ["c", "b", "a"] and bs.LAST["changed"] == ["app.txt"] and not bs.LAST["self_changed"]


def test_self_update_flag_and_relaunch(world, monkeypatch):
    dev, user, _ = world
    (dev / "scripts").mkdir(); (dev / "scripts" / "bootstrap.py").write_text("# v1\n")
    git(dev, "add", "-A"); git(dev, "commit", "-q", "-m", "add launcher"); git(dev, "push", "-q", "origin", "main")
    bs.update("main")
    (dev / "scripts" / "bootstrap.py").write_text("# v2\n")
    git(dev, "add", "-A"); git(dev, "commit", "-q", "-m", "launcher v2"); git(dev, "push", "-q", "origin", "main")
    # main(): update, then run the new launcher once with --relaunched
    calls = []
    monkeypatch.setattr(bs.subprocess, "call", lambda cmd, **k: (calls.append(cmd), 0)[1])
    monkeypatch.setattr(bs, "ensure_env", lambda: None); monkeypatch.setattr(bs, "ensure_models", lambda: None)
    assert bs.main([]) == 0
    assert bs.LAST["self_changed"] and len(calls) == 1 and "--relaunched" in calls[0] and "--no-update" in calls[0]
    calls.clear()
    assert bs.main(["--relaunched", "--no-update", "--no-launch"]) == 0 and calls == []     # the relaunched copy never loops


def test_reindex_hint_when_analysis_version_changes(world):
    dev, user, _ = world
    f = dev / "posefinder" / "analysis"; f.mkdir(parents=True)
    (f / "features.py").write_text("ANALYSIS_VERSION = 3\n")
    git(dev, "add", "-A"); git(dev, "commit", "-q", "-m", "v3"); git(dev, "push", "-q", "origin", "main"); bs.update("main")
    assert not bs.LAST["reindex"]
    (f / "features.py").write_text("ANALYSIS_VERSION = 4\n")
    git(dev, "add", "-A"); git(dev, "commit", "-q", "-m", "v4"); git(dev, "push", "-q", "origin", "main"); bs.update("main")
    assert bs.LAST["reindex"]


def test_follows_other_branch_and_falls_back_to_default(world, tmp_path):
    dev, user, origin = world
    git(dev, "checkout", "-q", "-b", "next"); (dev / "app.txt").write_text("from next\n")
    git(dev, "commit", "-qam", "next work"); git(dev, "push", "-q", "origin", "next")
    msg = bs.update("next")
    assert "updated" in msg and (user / "app.txt").read_text() == "from next\n"
    assert subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=user, capture_output=True, text=True).stdout.strip() == "next"
    msg = bs.update("does-not-exist")
    assert "not found on GitHub, following 'main'" in msg and (user / "app.txt").read_text() == "v1\n"
    assert subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=user, capture_output=True, text=True).stdout.strip() == "main"


def test_configured_branch(world):
    dev, user, _ = world
    assert bs.configured_branch() == "main"
    (user / "config.local.toml").write_text('[server]\nport = 9\n\n[update]\nbranch = "release"\n')
    assert bs.configured_branch() == "release"
    (user / "config.local.toml").write_text("[models]\nroots = []\n")
    assert bs.configured_branch() == "main"


def test_friendly_errors():
    assert "private" in bs.friendly_git_error("remote: Repository not found.\nfatal: Authentication failed for 'https://github.com/x/y'")
    assert "no internet" in bs.friendly_git_error("fatal: unable to access 'https://github.com/': Could not resolve host: github.com")
    assert bs.friendly_git_error("") == "unknown error"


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
