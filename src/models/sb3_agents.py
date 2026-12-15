"""Continuous-action agents (SAC, TD3, PPO from Stable-Baselines3) on the ego-attention encoder.

``build_sb3_agent(agent_cfg, env)`` takes ``config["agent"]`` of an algorithm profile
(``train/algos/<profile>.json``, loaded with ``load_config(algo=<profile>)``)::

    algo                    "sac" | "td3" | "ppo"
    device                  SB3 device ("auto", "cpu", "cuda")
    n_envs                  number of parallel envs used for training (read by the training script)
    policy_class            optional: "MlpPolicy" (default), "BoundedMeanPolicy", "SquashedGaussianPPOPolicy" or
                            "StateDependentStdSquashedGaussianPPOPolicy" (all PPO only, ppo_policies.py)
    policy                  SB3 policy kwargs; net_arch = hidden layers of every actor / critic head
    action_noise            (TD3) {"type": "normal", "sigma": s}, in normalized action units
    learning_rate_schedule  optional: {"type": "linear", "initial": a, "final": b}; replaces
                            hyperparameters.learning_rate
    hyperparameters         passed unchanged to the SB3 constructor (gamma, learning_rate, ...)
    model                   model_conf.json: the encoder (see encoder.py)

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
from src.models.ppo_policies import (BoundedMeanPolicy, SquashedGaussianPPOPolicy,
                                     StateDependentStdSquashedGaussianPPOPolicy)

ALGOS = {"sac": SAC, "td3": TD3, "ppo": PPO}
POLICY_CLASSES = {"MlpPolicy": "MlpPolicy", "BoundedMeanPolicy": BoundedMeanPolicy,
                  "SquashedGaussianPPOPolicy": SquashedGaussianPPOPolicy,
                  "StateDependentStdSquashedGaussianPPOPolicy": StateDependentStdSquashedGaussianPPOPolicy}
PPO_ONLY_POLICIES = {"BoundedMeanPolicy", "SquashedGaussianPPOPolicy", "StateDependentStdSquashedGaussianPPOPolicy"}


def algo_class(agent_cfg):
    algo = agent_cfg.get("algo")
    if algo not in ALGOS:
        raise ValueError(f"unknown algo '{algo}', expected one of {sorted(ALGOS)}")
    return ALGOS[algo]


def policy_class(agent_cfg):
    """``agent.policy_class`` resolved to what the SB3 constructor takes (default ``"MlpPolicy"``)."""
    name = agent_cfg.get("policy_class", "MlpPolicy")
    if name not in POLICY_CLASSES:
        raise ValueError(f"unknown policy_class '{name}', expected one of {sorted(POLICY_CLASSES)}")
    if name in PPO_ONLY_POLICIES and agent_cfg.get("algo") != "ppo":
        raise ValueError(f"policy_class '{name}' is only supported with algo 'ppo', not '{agent_cfg.get('algo')}'")
    return POLICY_CLASSES[name]


class LinearSchedule:
    """Learning rate ``final + (initial - final) * p``, with p = SB3's ``progress_remaining`` (1 at the start, 0 at
    the end) clamped to [0, 1]: the last rollout can overshoot ``total_timesteps``, which makes p negative.
    A named class (not a lambda) so a saved model unpickles it."""

    def __init__(self, initial, final):
        self.initial = float(initial)
        self.final = float(final)

    def __call__(self, progress_remaining):
        p = min(max(progress_remaining, 0.0), 1.0)
        return self.final + (self.initial - self.final) * p

    def __repr__(self):
        return f"LinearSchedule(initial={self.initial}, final={self.final})"


def learning_rate_schedule(schedule_cfg):
    """``{"type": "linear", "initial": a, "final": b}`` -> ``LinearSchedule(a, b)``."""
    if schedule_cfg.get("type") != "linear":
        raise ValueError(f"unsupported learning_rate_schedule type '{schedule_cfg.get('type')}'")
    return LinearSchedule(schedule_cfg["initial"], schedule_cfg["final"])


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
    policy = policy_class(agent_cfg)
    kwargs = copy.deepcopy(agent_cfg["hyperparameters"])
    if "action_noise" in agent_cfg:
        kwargs["action_noise"] = _action_noise(agent_cfg["action_noise"], env.action_space)
    if "learning_rate_schedule" in agent_cfg:
        kwargs["learning_rate"] = learning_rate_schedule(agent_cfg["learning_rate_schedule"])
    model = cls(policy, env, policy_kwargs=policy_kwargs(agent_cfg), seed=seed, device=agent_cfg["device"],
                tensorboard_log=tensorboard_log, verbose=verbose, **kwargs)
    return ContinuousAgent(model)


def load_sb3_agent(agent_cfg, path, env=None, verify=True, **kwargs):
    """Load a ``.zip`` checkpoint saved by ``ContinuousAgent.save``; ``env`` is needed only to continue training.

    ``kwargs`` (e.g. ``tensorboard_log``) are set on the loaded SB3 model. The policy class (e.g.
    ``BoundedMeanPolicy``, ``SquashedGaussianPPOPolicy``, ``StateDependentStdSquashedGaussianPPOPolicy``) and the learning-rate schedule are restored from the checkpoint itself.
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
