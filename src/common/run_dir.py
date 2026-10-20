"""Timestamped output directories under ``runs/``."""
from datetime import datetime
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_DIR / "runs"


def make_run_dir(kind, description, root=None):
    """Create ``<root>/<kind>/<timestamp>_<description>`` (root defaults to ``runs/``); never reuses a dir."""
    parent = Path(root or RUNS_DIR) / kind
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path, i = parent / f"{stamp}_{description}", 1
    while path.exists():
        path, i = parent / f"{stamp}-{i}_{description}", i + 1
    path.mkdir(parents=True)
    return path
