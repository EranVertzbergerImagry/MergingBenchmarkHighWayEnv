"""Continuous-action agents (SAC, TD3, PPO from Stable-Baselines3) on the ego-attention encoder.

``build_sb3_agent(agent_cfg, env)`` takes ``config["agent"]`` of an algorithm profile (``train/algos/<algo>.json``,
loaded with ``load_config(algo=...)``)::

    algo              "sac" | "td3" | "ppo"
    device            SB3 device ("auto", "cpu", "cuda")
    n_envs            number of parallel envs used for training (read by the training script)
    policy            SB3 policy kwargs; net_arch = hidden layers of every actor / critic head
    action_noise      (TD3) {"type": "normal", "sigma": s}, in normalized action units
    hyperparameters   passed unchanged to the SB3 constructor (gamma, learning_rate, ...)
    model             model_conf.json: the encoder (see encoder.py)

Every actor and critic gets its own copy of the encoder (``share_features_extractor: false``).

The returned ``ContinuousAgent`` has the same ``act(obs)`` / ``eval()`` interface as the rl-agents DQN, so
``src.common.rollout`` and ``src.evaluate`` run it unchanged. Checkpoints are SB3 ``.zip`` files with the same sha256
sidecar convention as the DQN's ``.tar`` checkpoints.
"""
import copy

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

from src.models.encoder import EgoAttentionExtractor
from src.models.models import verify_checksum, write_checksum

ALGOS = {"sac": SAC, "td3": TD3, "ppo": PPO}


def algo_class(agent_cfg):
    algo = agent_cfg.get("algo")
    if algo not in ALGOS:
        raise ValueError(f"unknown algo '{algo}', expected one of {sorted(ALGOS)}")
    return ALGOS[algo]


def _action_noise(noise_cfg, action_space):
    if not noise_cfg:
        return None
    if noise_cfg["type"] != "normal":
        raise ValueError(f"unsupported action noise '{noise_cfg['type']}'")
    n = action_space.shape[0]
    return NormalActionNoise(mean=np.zeros(n), sigma=noise_cfg["sigma"] * np.ones(n))


def policy_kwargs(agent_cfg):
    kwargs = copy.deepcopy(agent_cfg["policy"])
    kwargs["features_extractor_class"] = EgoAttentionExtractor
    kwargs["features_extractor_kwargs"] = {"model_cfg": copy.deepcopy(agent_cfg["model"])}
    return kwargs


def build_sb3_agent(agent_cfg, env, seed=None, tensorboard_log=None, verbose=0):
    """Create a new SAC / TD3 / PPO agent for ``env`` (a gym env or an SB3 VecEnv)."""
    cls = algo_class(agent_cfg)
    kwargs = copy.deepcopy(agent_cfg["hyperparameters"])
    if "action_noise" in agent_cfg:
        kwargs["action_noise"] = _action_noise(agent_cfg["action_noise"], env.action_space)
    model = cls("MlpPolicy", env, policy_kwargs=policy_kwargs(agent_cfg), seed=seed, device=agent_cfg["device"],
                tensorboard_log=tensorboard_log, verbose=verbose, **kwargs)
    return ContinuousAgent(model)


def load_sb3_agent(agent_cfg, path, env=None, verify=True, **kwargs):
    """Load a ``.zip`` checkpoint saved by ``ContinuousAgent.save``; ``env`` is needed only to continue training.

    ``kwargs`` (e.g. ``tensorboard_log``) are set on the loaded SB3 model.
    """
    if verify:
        verify_checksum(path)
    model = algo_class(agent_cfg).load(str(path), env=env, device=agent_cfg["device"], **kwargs)
    return ContinuousAgent(model)


def actor_extractor(model):
    """The encoder that feeds the policy (actor) network."""
    policy = model.policy
    if hasattr(policy, "actor"):  # SAC, TD3
        return policy.actor.features_extractor
    return policy.pi_features_extractor  # PPO (equal to features_extractor when shared)


def critic_extractors(model):
    """The encoders that feed the critic / value network(s)."""
    policy = model.policy
    if hasattr(policy, "critic"):  # SAC, TD3: one extractor shared by the twin Q-networks
        return [policy.critic.features_extractor]
    return [policy.vf_features_extractor]


class ContinuousAgent:
    """Wraps an SB3 model with the DQN agent's interface: ``act(obs)``, ``eval()``, ``save(path)``."""

    def __init__(self, model):
        self.model = model
        self.deterministic = False
        self.previous_state = None  # last observation acted on (read by the visualization, like the DQN's)

    @property
    def algo(self):
        return type(self.model).__name__.lower()

    @property
    def device(self):
        return self.model.device

    def eval(self):
        """Deterministic actions (evaluation)."""
        self.deterministic = True
        self.model.policy.set_training_mode(False)
        return self

    def train(self):
        """Stochastic actions (exploration)."""
        self.deterministic = False
        return self

    def act(self, obs):
        """Action for one observation: float32 array of shape (1,) in [-1, 1]."""
        self.previous_state = obs
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def attention(self, obs):
        """Ego attention weights of the actor's encoder, shape (heads, 1, vehicles), for one observation."""
        x = torch.tensor(np.asarray(obs)[None], dtype=torch.float, device=self.model.device)
        with torch.no_grad():
            return actor_extractor(self.model).get_attention_matrix(x).squeeze(0).cpu().numpy()

    def save(self, path):
        """Save to ``path`` (must end in .zip) and write its sha256 sidecar."""
        path = str(path)
        if not path.endswith(".zip"):
            raise ValueError(f"SB3 checkpoints must end in .zip, got {path}")
        self.model.save(path)
        write_checksum(path)
        return path
