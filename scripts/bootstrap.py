"""Pose Finder launcher: update from GitHub, prepare the Python environment, start the app.

Stdlib only, so it runs with any system Python 3.10+ before the virtualenv exists.
Every step degrades gracefully: no Git, no internet or no GitHub sign-in just means "run what is installed".

Usage: python scripts/bootstrap.py [--no-update] [--no-launch] [--branch main] [--no-browser]
"""
import argparse
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
STAMP = VENV / ".requirements.sha256"
LOG = ROOT / "logs" / "launch.log"
MIN_PY = (3, 10)


def log(msg: str) -> None:
    print(msg, flush=True)
    try:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
    except OSError:
        pass


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd, timeout=None, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, **kw)


# ---------------------------------------------------------------- update
def update(branch: str, timeout: int = 25) -> str:
    """Pull the latest release from GitHub. Returns a short status string; never raises."""
    if not (ROOT / ".git").exists():
        return "skipped (not a git checkout)"
    if shutil.which("git") is None:
        return "skipped (Git is not installed - see START-HERE.txt)"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")  # never hang on a hidden password prompt
    try:
        before = run(["git", "rev-parse", "HEAD"], timeout=10).stdout.strip()
        # The first pull may need GitHub's browser sign-in (Git Credential Manager), so allow it to prompt there.
        interactive = not (ROOT / ".git" / "pose_finder_signed_in").exists()
        if interactive:
            env.pop("GIT_TERMINAL_PROMPT")
        r = run(["git", "fetch", "origin", branch], timeout=120 if interactive else timeout, env=env)
        if r.returncode != 0:
            err = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["unknown error"]
            return f"could not reach GitHub ({err[0][:120]}); running the installed version"
        (ROOT / ".git" / "pose_finder_signed_in").write_text("ok")
        r = run(["git", "merge", "--ff-only", f"origin/{branch}"], timeout=timeout, env=env)
        if r.returncode != 0:
            return ("update not applied: you have local changes to program files "
                    "(your settings and data are safe); running the installed version")
        after = run(["git", "rev-parse", "HEAD"], timeout=10).stdout.strip()
        if before == after:
            return "up to date"
        n = run(["git", "rev-list", "--count", f"{before}..{after}"], timeout=10).stdout.strip() or "?"
        return f"updated ({n} new change{'s' if n != '1' else ''})"
    except subprocess.TimeoutExpired:
        return "timed out; running the installed version"
    except OSError as e:
        return f"skipped ({e})"


# ---------------------------------------------------------------- environment
def requirements_hash() -> str:
    return hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()


def ensure_env() -> None:
    """Create the venv and (re)install packages only when requirements.txt changed."""
    if not venv_python().exists():
        log("First run: creating the Python environment (a few minutes, needs internet once)...")
        venv.EnvBuilder(with_pip=True, clear=False).create(VENV)
    want = requirements_hash()
    have = STAMP.read_text().strip() if STAMP.exists() else ""
    if have == want:
        return
    log("Installing / updating packages...")
    py = str(venv_python())
    subprocess.check_call([py, "-m", "pip", "install", "--disable-pip-version-check", "-q", "--upgrade", "pip"], cwd=ROOT)
    subprocess.check_call([py, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"], cwd=ROOT)
    STAMP.write_text(want)


def ensure_models() -> None:
    subprocess.call([str(venv_python()), "-m", "posefinder.analysis.models"], cwd=ROOT)


# ---------------------------------------------------------------- start
def port_in_use(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def already_running(host: str, port: int) -> bool:
    """True if a Pose Finder is already serving on host:port."""
    if not port_in_use(host, port):
        return False
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def server_address() -> tuple[str, int]:
    sys.path.insert(0, str(ROOT))
    from posefinder import config

    c = config.load()["server"]
    return c["host"], int(c["port"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--no-launch", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--branch", default="main")
    a = ap.parse_args(argv)

    if sys.version_info < MIN_PY:
        log(f"Python {MIN_PY[0]}.{MIN_PY[1]}+ is required (found {sys.version.split()[0]}). See START-HERE.txt.")
        return 2

    log("Pose Finder")
    if not a.no_update:
        log("Checking GitHub for updates... " + update(a.branch))
    try:
        ensure_env()
        ensure_models()
    except subprocess.CalledProcessError as e:
        log(f"Setup failed ({e}). Check your internet connection and run again. Details: {LOG}")
        return 1
    if a.no_launch:
        return 0

    host, port = server_address()
    if already_running(host, port):
        log("Pose Finder is already running - opening it.")
        if not a.no_browser:
            webbrowser.open(f"http://{host}:{port}")
        return 0
    if port_in_use(host, port):
        log(f"Port {port} is used by another program. Change [server] port in config.local.toml and run again.")
        return 3
    args = [str(venv_python()), "-m", "posefinder"] + (["--no-browser"] if a.no_browser else [])
    log(f"Starting at http://{host}:{port}  (close this window to stop)")
    return subprocess.call(args, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
