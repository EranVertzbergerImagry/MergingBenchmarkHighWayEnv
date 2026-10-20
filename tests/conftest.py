"""Shared pytest configuration.

The same tests run against two implementations, selected with ``--impl``:
  legacy  experiments/7_Social_attention_generalization (the oracle the goldens were recorded from)
  new     the migrated ``src`` package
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

CHECKPOINT_CANDIDATES = [
    REPO_DIR / "src" / "models" / "checkpoints" / "exp7_reference.tar",
    REPO_DIR / "experiments" / "7_Social_attention_generalization" / "data" / "runs"
    / "2026-03-10_11-18-09_ego_attention_2h_random_dest_ego_centric_reference" / "checkpoint-final.tar",
]


def pytest_addoption(parser):
    parser.addoption("--impl", choices=["legacy", "new"], default=os.environ.get("TEST_IMPL", "legacy"),
                     help="Implementation under test")
    parser.addoption("--run-slow", action="store_true", help="Also run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running regression test (needs --run-slow)")
    config.addinivalue_line("markers", "display: needs pygame display (runs headless with SDL dummy driver)")
    config.addinivalue_line("markers", "new_only: tests behaviour that exists only in the migrated code")


def pytest_collection_modifyitems(config, items):
    impl = config.getoption("--impl")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(pytest.mark.skip(reason="slow test, use --run-slow"))
        if "new_only" in item.keywords and impl != "new":
            item.add_marker(pytest.mark.skip(reason="exists only in the migrated code (--impl new)"))


@pytest.fixture(scope="session")
def impl(pytestconfig):
    return importlib.import_module(f"adapters.{pytestconfig.getoption('--impl')}")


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
