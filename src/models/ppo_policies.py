"""PPO policies with a different action parameterization than SB3's default ``MlpPolicy``.

``BoundedMeanPolicy`` (profile ``ppo_v2``, experiment 1 of the PPO stabilization): the Gaussian mean is
``tanh(action_net(latent))``, so it always lies in the action space [-1, 1].
"""
import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class BoundedMeanPolicy(ActorCriticPolicy):
    """PPO policy whose Gaussian mean is tanh-bounded to [-1, 1] (the action space).

    The sample is still Gaussian and SB3 still clips it to the action space before env.step,
    but the mean can no longer drift outside [-1, 1], where every sample would be clipped to the same action.
    log_prob / entropy are those of the unsquashed Gaussian (unchanged PPO math).
    Deterministic actions (``predict(..., deterministic=True)``) are the mean, so they are always in [-1, 1].
    """

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            raise ValueError(f"BoundedMeanPolicy needs a DiagGaussianDistribution (a Box action space and "
                             f"use_sde=False), got {type(self.action_dist).__name__}")

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = torch.tanh(self.action_net(latent_pi))
        return self.action_dist.proba_distribution(mean_actions, self.log_std)
