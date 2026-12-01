#!/bin/bash
#
# One-stop environment setup: virtualenv, pinned dependencies, rl-agents compatibility patches,
# editable install of this package, smoke test.
#
#   ./setup.sh           create venv/ if missing, install / update everything
#   ./setup.sh --clean   delete venv/ first and rebuild from scratch
#
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/venv"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"

if [ "$1" == "--clean" ] && [ -d "$VENV" ]; then
    echo "[0/5] Removing $VENV"
    rm -rf "$VENV"
fi

if [ ! -d "$VENV" ]; then
    echo "[1/5] Creating virtualenv with $PYTHON_BIN"
    "$PYTHON_BIN" -m venv "$VENV"
else
    echo "[1/5] Using existing virtualenv $VENV"
fi
source "$VENV/bin/activate"

echo "[2/5] Installing pinned dependencies (requirements.txt)"
pip install --upgrade pip --quiet
pip install -r "$ROOT/requirements.txt" --quiet

echo "[3/5] Patching rl-agents for gymnasium 1.x / NumPy 2 / gymnasium wrappers"
python - <<'PY'
import importlib.util
import pathlib
import re

rl = pathlib.Path(importlib.util.find_spec("rl_agents").submodule_search_locations[0])


def patch(path, replacements, label):
    """Apply (regex, replacement) pairs. Each regex no longer matches once applied, so re-running is a no-op."""
    src = path.read_text()
    new = src
    for pattern, repl in replacements:
        new = re.sub(pattern, lambda _: repl, new, flags=re.M)
    if new != src:
        path.write_text(new)
        print(f"      patched {label}")
    else:
        print(f"      {label}: already patched")


# 1. capped_cubic_video_schedule was removed from gymnasium.wrappers in gymnasium 1.x
patch(rl / "trainer" / "evaluation.py", [(
    r"^from gymnasium\.wrappers import RecordVideo, RecordEpisodeStatistics, capped_cubic_video_schedule$",
    "from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics\n"
    "try:\n"
    "    from gymnasium.wrappers import capped_cubic_video_schedule\n"
    "except ImportError:\n"
    "    def capped_cubic_video_schedule(episode_id: int) -> bool:\n"
    "        if episode_id < 1000:\n"
    "            return int(round(episode_id ** (1.0 / 3))) ** 3 == episode_id\n"
    "        else:\n"
    "            return episode_id % 1000 == 0",
)], "trainer/evaluation.py (video schedule)")

# 2. gym.logger.INFO / set_level were removed in gymnasium 1.x
patch(rl / "trainer" / "logger.py", [
    (r"^def configure\(config=\{\}, gym_level=gym\.logger\.INFO\):$",
     'def configure(config={}, gym_level=getattr(gym.logger, "INFO", __import__("logging").INFO)):'),
    (r"^    gym\.logger\.set_level\(gym_level\)$",
     "    if hasattr(gym.logger, 'set_level'):\n"
     "        gym.logger.set_level(gym_level)\n"
     "    elif hasattr(gym.logger, 'min_level'):\n"
     "        gym.logger.min_level = gym_level"),
], "trainer/logger.py")

# 3. np.infty was removed in NumPy 2.0
count = 0
for py in rl.rglob("*.py"):
    src = py.read_text()
    if "np.infty" in src:
        py.write_text(src.replace("np.infty", "np.inf"))
        count += 1
print(f"      np.infty -> np.inf in {count} file(s)" if count else "      np.infty: already patched")

# 4. the attention overlay must reach the env through gymnasium wrappers
patch(rl / "agents" / "deep_q_network" / "graphics.py", [
    (r"agent\.env\.observation_type", "agent.env.unwrapped.observation_type"),
    (r"agent\.env\.vehicle", "agent.env.unwrapped.vehicle"),
    (r"agent\.env\.road", "agent.env.unwrapped.road"),
], "agents/deep_q_network/graphics.py")
PY

echo "[4/5] Installing this package in editable mode (import src)"
pip install -e "$ROOT" --no-deps --quiet

echo "[5/5] Smoke test"
python - <<'PY'
import gymnasium as gym

import src  # noqa: F401  registers intersection-random-spawn-v0
from src.models.models import REFERENCE_CHECKPOINT, verify_checksum
from src.simulation.env_factory import make_env
from src.common.config import load_config

env = make_env(load_config()["env"])
obs, _ = env.reset(seed=0)
for _ in range(3):
    obs, *_ = env.step(env.action_space.sample())
env.close()
print(f"      environment OK, observation shape {obs.shape}")

from src.models.sb3_agents import build_sb3_agent
cfg = load_config(algo="sac", sets=["agent.device=cpu"])
env = make_env(cfg["env"])
obs, _ = env.reset(seed=0)
action = build_sb3_agent(cfg["agent"], env, seed=0).eval().act(obs)
obs, *_ = env.step(action)
env.close()
print(f"      continuous-action env + SAC agent OK, action {action}")
if REFERENCE_CHECKPOINT.exists():
    print(f"      reference checkpoint OK (sha256 verified: {verify_checksum(REFERENCE_CHECKPOINT)})")
else:
    print(f"      NOTE: reference checkpoint missing, copy it to {REFERENCE_CHECKPOINT}")
PY

echo ""
echo "Done. Activate with:  source venv/bin/activate"
echo "Then e.g.:            python -m src.evaluate.evaluate --reference --episodes 100"
echo "                      pytest"
