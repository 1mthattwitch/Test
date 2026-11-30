"""Pose Finder launcher: update from GitHub, prepare the Python environment, start the app.

Stdlib only, so it runs with any system Python 3.10+ before the virtualenv exists.
Every step degrades gracefully: no Git, no internet or no GitHub sign-in just means "run what is installed".

Usage: python scripts/bootstrap.py [--no-update] [--no-launch] [--branch main] [--no-browser]
"""
import argparse
import hashlib
import os
import re
import shutil
import socket
import subprocess
import sys
import time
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
LAST: dict = {}   # details of the most recent update() call: applied, subjects, self_changed, reindex, backup


def configured_branch(default: str = "main") -> str:
    """[update] branch in config.local.toml (or config.toml); 'main' unless the user chose otherwise."""
    for name in ("config.local.toml", "config.toml"):
        p = ROOT / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^\[update\][^\[]*?^\s*branch\s*=\s*[\"']([^\"']+)[\"']", text, re.S | re.M)
        if m:
            return m.group(1).strip()
    return default


def friendly_git_error(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ("authentication failed", "could not read username", "terminal prompts disabled", "repository not found", "403", "invalid username or password")):
        return ("GitHub did not accept the sign-in (the repository is private). Run run.bat again and approve the GitHub "
                "sign-in in your browser, or see START-HERE.txt step 3")
    if any(k in t for k in ("could not resolve host", "unable to access", "timed out", "network is unreachable", "connection")):
        return "no internet connection to GitHub"
    last = (text or "").strip().splitlines()[-1:] or ["unknown error"]
    return last[0][:140]


def remote_default_branch(env) -> str | None:
    r = run(["git", "ls-remote", "--symref", "origin", "HEAD"], timeout=30, env=env)
    m = re.search(r"ref:\s+refs/heads/(\S+)\s+HEAD", r.stdout or "")
    return m.group(1) if m else None


def analysis_version(ref: str) -> int | None:
    r = run(["git", "show", f"{ref}:posefinder/analysis/features.py"], timeout=10)
    m = re.search(r"ANALYSIS_VERSION\s*=\s*(\d+)", r.stdout or "")
    return int(m.group(1)) if m else None


def _backup_local_edits(files: list[str], head: str) -> Path | None:
    if not files:
        return None
    dest = ROOT / "logs" / ("backup-" + time.strftime("%Y%m%d-%H%M%S"))
    for f in files:
        src = ROOT / f
        if src.is_file():
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / f)
    (dest / "NOTE.txt").write_text(f"Your edits to program files, saved before updating from GitHub (was at commit {head}).\n"
                                   + "\n".join(files) + "\n", encoding="utf-8")
    return dest


def update(branch: str, timeout: int = 25) -> str:
    """Bring the program files up to date with GitHub. Returns a one-line status; never raises.
    Local edits to program files are backed up to logs/backup-*/ and replaced; user data is git-ignored and untouched."""
    LAST.clear()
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
        note = ""
        r = run(["git", "fetch", "origin", branch], timeout=120 if interactive else timeout, env=env)
        if r.returncode != 0 and "couldn't find remote ref" in (r.stderr or "").lower():
            fb = remote_default_branch(env)
            if fb and fb != branch:
                note = f" (branch '{branch}' not found on GitHub, following '{fb}')"
                branch = fb
                r = run(["git", "fetch", "origin", branch], timeout=timeout, env=env)
        if r.returncode != 0:
            return f"could not reach GitHub ({friendly_git_error(r.stderr or r.stdout)}); running the installed version"
        (ROOT / ".git").joinpath("pose_finder_signed_in").write_text("ok")
        target = run(["git", "rev-parse", f"origin/{branch}"], timeout=10).stdout.strip()
        current = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], timeout=10).stdout.strip()
        if before == target and current == branch:
            return "up to date" + note
        dirty = [ln[3:].strip().strip('"') for ln in run(["git", "status", "--porcelain", "--untracked-files=no"], timeout=20).stdout.splitlines() if ln.strip()]
        backup = _backup_local_edits(dirty, before[:10])
        if current != branch:
            r = run(["git", "checkout", "-q", "-f", "-B", branch, f"origin/{branch}"], timeout=timeout, env=env)
        else:
            r = run(["git", "reset", "--hard", "-q", f"origin/{branch}"], timeout=timeout, env=env)
        if r.returncode != 0:
            return f"update not applied ({friendly_git_error(r.stderr)}); running the installed version"
        after = run(["git", "rev-parse", "HEAD"], timeout=10).stdout.strip()
        changed = run(["git", "diff", "--name-only", before, after], timeout=20).stdout.split() if before != after else []
        subjects = [x for x in run(["git", "log", "--format=%s", "-n", "5", f"{before}..{after}"], timeout=20).stdout.splitlines() if x] if before != after else []
        n = run(["git", "rev-list", "--count", f"{before}..{after}"], timeout=10).stdout.strip() if before != after else "0"
        v_old, v_new = analysis_version(before), analysis_version(after)
        LAST.update(applied=before != after, subjects=subjects, changed=changed, backup=str(backup) if backup else "",
                    self_changed="scripts/bootstrap.py" in changed, reindex=bool(v_old and v_new and v_old != v_new))
        if before == after:
            return "up to date" + note + (f" (your edits to {len(dirty)} program file(s) were saved in logs/{backup.name} and reset)" if backup else "")
        msg = (f"updated ({n} new change{'s' if n != '1' else ''})" if n != "0" else f"switched to {branch} at {after[:7]}") + note
        if subjects:
            msg += ": " + "; ".join(subjects[:5])
        if backup:
            msg += f". Your edits to {len(dirty)} program file(s) were saved in logs/{backup.name}"
        return msg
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
    ap.add_argument("--branch", default=None, help="default: [update] branch in config.local.toml, else main")
    ap.add_argument("--relaunched", action="store_true", help=argparse.SUPPRESS)
    raw = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(raw)

    if sys.version_info < MIN_PY:
        log(f"Python {MIN_PY[0]}.{MIN_PY[1]}+ is required (found {sys.version.split()[0]}). See START-HERE.txt.")
        return 2

    log("Pose Finder")
    if not a.no_update:
        log("Checking GitHub for updates... " + update(a.branch or configured_branch()))
        if LAST.get("reindex"):
            log("Photo analysis was improved in this update: click 'Index folders' once to refresh your photos.")
        if LAST.get("self_changed") and not a.relaunched:
            log("The launcher itself was updated - restarting it so the new version is used...")
            return subprocess.call([sys.executable, str(Path(__file__).resolve())] + [x for x in raw if x != "--no-update"] + ["--relaunched", "--no-update"])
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
        log("Pose Finder is already running - opening it." + (" An update was installed: close that window and click run.bat again to use it." if LAST.get("applied") else ""))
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
