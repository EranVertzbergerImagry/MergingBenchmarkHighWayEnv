"""Build the DQN agent, and save / load / verify checkpoints.

The network itself is rl-agents' ``EgoAttentionNetwork`` (configured by ``model_conf.json``); the DQN
hyper-parameters come from ``train/train.json``. Checkpoints are rl-agents ``.tar`` files (weights + optimizer).
A checkpoint may have a ``<name>.tar.sha256`` sidecar; when present it is verified on load.
"""
import copy
import hashlib
import json
from pathlib import Path

import torch
from rl_agents.agents.common.factory import load_agent

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
REFERENCE_CHECKPOINT = CHECKPOINT_DIR / "exp7_reference.tar"


class ChecksumError(Exception):
    pass


def build_agent(agent_cfg, env):
    """Create an rl-agents agent (``agent_cfg["__class__"]``, normally ``DQNAgent``) for ``env``."""
    return load_agent(copy.deepcopy(agent_cfg), env)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checksum_path(path):
    return Path(f"{path}.sha256")


def write_checksum(path):
    checksum_path(path).write_text(f"{sha256_of(path)}  {Path(path).name}\n")


def verify_checksum(path):
    """True if the sidecar exists and matches, False if there is no sidecar; raises ``ChecksumError`` otherwise."""
    sidecar = checksum_path(path)
    if not sidecar.exists():
        return False
    expected, actual = sidecar.read_text().split()[0], sha256_of(path)
    if expected != actual:
        raise ChecksumError(f"{path}: sha256 {actual} does not match {sidecar.name} ({expected})")
    return True


def load_checkpoint(agent, path, verify=True):
    if verify:
        verify_checksum(path)
    agent.load(str(path))


def save_checkpoint(agent, path):
    agent.save(str(path))
    write_checksum(path)


def load_policy(agent_cfg, path, env, verify=True):
    """Load any checkpoint: ``.tar`` -> rl-agents DQN, ``.zip`` -> SB3 agent (``agent_cfg`` from the matching profile).

    The returned agent is in evaluation mode and has ``act(obs)``.
    """
    suffix = Path(path).suffix
    if suffix == ".tar":
        agent = build_agent(agent_cfg, env)
        load_checkpoint(agent, path, verify=verify)
    elif suffix == ".zip":
        from src.models.sb3_agents import load_sb3_agent  # SB3 import only when needed
        agent = load_sb3_agent(agent_cfg, path, verify=verify)
    else:
        raise ValueError(f"unknown checkpoint type '{suffix}' ({path}); expected .tar (DQN) or .zip (SB3)")
    agent.eval()
    return agent


def infer_algo(checkpoint):
    """Algorithm profile of a checkpoint: ``None`` (the default DQN) for ``.tar``; for ``.zip`` the ``profile`` of the
    training run's ``config.json`` next to it (``agent.algo`` for runs made before profiles were recorded)."""
    checkpoint = Path(checkpoint)
    if checkpoint.suffix != ".zip":
        return None
    run_config = checkpoint.parent / "config.json"
    if not run_config.exists():
        raise ValueError(f"can't tell the algorithm of {checkpoint} (no config.json next to it): pass --algo")
    with open(run_config) as f:
        config = json.load(f)
    return config.get("profile") or config["agent"]["algo"]


def q_values(agent, obs):
    """Q-value of each action (SLOWER, IDLE, FASTER) for one observation."""
    return agent.get_state_action_values(obs)


def attention(agent, obs):
    """Ego attention weights, shape (heads, 1, vehicles), for one observation."""
    x = torch.tensor(obs[None], dtype=torch.float).to(agent.device)
    with torch.no_grad():
        return agent.value_net.get_attention_matrix(x).squeeze(0).cpu().numpy()
