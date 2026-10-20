"""The single environment factory used by training, evaluation, visualization and debugging."""
import gymnasium as gym

from src.simulation.ego_centric_wrapper import EgoCentricWrapper

BOOKKEEPING_KEYS = ("id", "import_module")


def make_env(env_cfg, render_mode=None):
    """Build the env described by ``env_cfg`` (needs ``id``), wrapped with ``EgoCentricWrapper``.

    ``render_mode`` is ``None`` / ``"rgb_array"`` (off-screen) or ``"human"`` (pygame window).
    """
    config = {k: v for k, v in env_cfg.items() if k not in BOOKKEEPING_KEYS}
    env = gym.make(env_cfg["id"], render_mode=render_mode or "rgb_array", config=config)
    return EgoCentricWrapper(env)


def seed_env(env, seed):
    """Seed the env's traffic RNG and its action space."""
    env.reset(seed=seed)
    env.action_space.seed(seed)
