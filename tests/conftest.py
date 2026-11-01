"""Shared pytest configuration.

Tests talk to the code through ``adapters/new.py`` (a thin API over ``src``). The golden files in
``golden/data`` were recorded from the original experiment-7 code before the migration; the tests assert the
migrated code still reproduces them exactly.
"""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest

# Headless pygame for demo / viewer tests
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parent
GOLDEN_DIR = TESTS_DIR / "golden" / "data"

CHECKPOINT_CANDIDATES = [REPO_DIR / "src" / "models" / "checkpoints" / "exp7_reference.tar"]


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", help="Also run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running regression test (needs --run-slow)")
    config.addinivalue_line("markers", "display: needs pygame display (runs headless with SDL dummy driver)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(pytest.mark.skip(reason="slow test, use --run-slow"))


@pytest.fixture(scope="session")
def impl():
    return importlib.import_module("adapters.new")


@pytest.fixture
def ref_config():
    """Unified reference config of the experiment-7 model, forced to CPU for portable determinism."""
    with open(GOLDEN_DIR / "reference_config.json") as f:
        config = json.load(f)
    config["agent"]["device"] = "cpu"
    return copy.deepcopy(config)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="session")
def ref_checkpoint():
    """Path of the local reference checkpoint (not in git). Skips when absent, fails when corrupted."""
    expected = (GOLDEN_DIR / "reference_checkpoint.sha256").read_text().split()[0]
    candidates = [Path(os.environ["EXP7_CHECKPOINT"])] if "EXP7_CHECKPOINT" in os.environ else []
    for path in candidates + CHECKPOINT_CANDIDATES:
        if path.exists():
            assert sha256_of(path) == expected, f"{path} is not the reference checkpoint (sha256 mismatch)"
            return path
    pytest.skip("reference checkpoint not found; set EXP7_CHECKPOINT or copy it to src/models/checkpoints/")


@pytest.fixture
def ref_agent(impl, ref_config, ref_checkpoint):
    env = impl.make_env(ref_config["env"])
    agent = impl.build_agent(ref_config["agent"], env)
    impl.load_checkpoint(agent, ref_checkpoint)
    agent.eval()
    yield agent, env
    env.close()
