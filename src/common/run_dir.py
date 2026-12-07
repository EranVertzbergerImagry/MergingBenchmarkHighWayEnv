"""Timestamped output directories under ``runs/``."""
import re
from datetime import datetime
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_DIR / "runs"


def slug(text):
    """``text`` made safe for a folder name: runs of other characters than letters, digits, ``.``, ``_``, ``-``
    become ``_`` (e.g. ``"Improving PPO"`` -> ``"Improving_PPO"``)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "run"


def make_run_dir(kind, description, root=None):
    """Create ``<root>/<kind>/<timestamp>_<slug(description)>`` (root defaults to ``runs/``); never reuses a dir."""
    parent = Path(root or RUNS_DIR) / kind
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = slug(description)
    path, i = parent / f"{stamp}_{name}", 1
    while path.exists():
        path, i = parent / f"{stamp}-{i}_{name}", i + 1
    path.mkdir(parents=True)
    return path
