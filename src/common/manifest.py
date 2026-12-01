"""``manifest.json``: what is needed to reproduce or audit a run (code version, packages, device, timing)."""
import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
PACKAGES = ("gymnasium", "highway-env", "rl-agents", "stable-baselines3", "torch", "numpy")


def git_info(repo_dir=REPO_DIR):
    """``{"commit": sha or None, "dirty": bool or None}`` (None when git or the repo is unavailable)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True).stdout
    try:
        return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def package_versions(packages=PACKAGES):
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_manifest(**extra):
    return {"created_at": datetime.now().isoformat(timespec="seconds"), "git": git_info(),
            "python": platform.python_version(), "packages": package_versions(), **extra}


def write_manifest(path, **extra):
    manifest = build_manifest(**extra)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest
