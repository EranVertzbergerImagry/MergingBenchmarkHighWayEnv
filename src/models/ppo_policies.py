"""PPO policies with a different action parameterization than SB3's default ``MlpPolicy``.

``BoundedMeanPolicy`` (profile ``ppo_v2``, experiment 1 of the PPO stabilization): the Gaussian mean is
``tanh(action_net(latent))``, so it always lies in the action space [-1, 1].

``SquashedGaussianPPOPolicy`` (profile ``ppo_v3``, experiment 2): a correctly squashed Gaussian. The latent
``z ~ N(mu, sigma)`` has an unbounded mean ``mu = action_net(latent)``; the executed action is ``a = tanh(z)``, and
log probabilities are those of ``a`` (change of variables, tanh Jacobian included).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution, sum_independent_dims
from stable_baselines3.common.policies import ActorCriticPolicy

LOG2 = math.log(2.0)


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


def tanh_log_det_jacobian(z):
    """``log(1 - tanh(z)^2) = 2 (log 2 - z - softplus(-2 z))``, element-wise; finite for every finite ``z``
    (the naive form is ``log(0) = -inf`` once ``tanh(z)`` rounds to +-1, i.e. |z| > ~9 in float32)."""
    return 2.0 * (LOG2 - z - F.softplus(-2.0 * z))


class TanhLatentGaussianDistribution(DiagGaussianDistribution):
    """Distribution of the bounded action ``a = tanh(z)``, ``z ~ N(mu, sigma)`` (diagonal), handled in the latent.

    The PPO-facing "action" of this distribution is the **latent** ``z``: ``sample()`` / ``mode()`` /
    ``get_actions()`` return ``z`` (``mode() = mu``), ``log_prob(z)`` is the log density of the *executed* action
    ``tanh(z)``::

        log pi(a | s) = sum_i [ log N(z_i; mu_i, sigma_i) - log(1 - tanh(z_i)^2) ]

    so the rollout buffer stores the exact latent sample and PPO never needs ``atanh`` of a stored action (no
    inverse-transform clamping). The Jacobian term doesn't depend on the policy parameters, so the PPO ratio
    ``exp(log pi_new(a) - log pi_old(a))`` of the same executed action equals the latent-Gaussian ratio exactly.
    ``SquashedGaussianPPOPolicy`` applies the tanh on the way to the env.

    ``entropy()`` is a one-sample Monte Carlo estimate of the squashed-action entropy
    ``H(a) = H(z) + E_z[log(1 - tanh(z)^2)]`` (a fresh reparameterized sample per state); it has no closed form.
    It is used by PPO only for ``train/entropy_loss`` (and the entropy bonus, which is 0 with ``ent_coef = 0``).
    """

    def log_prob(self, actions):
        return super().log_prob(actions) - sum_independent_dims(tanh_log_det_jacobian(actions))

    def entropy(self):
        z = self.distribution.rsample()
        return super().entropy() + sum_independent_dims(tanh_log_det_jacobian(z))


class SquashedGaussianPPOPolicy(ActorCriticPolicy):
    """PPO policy with a tanh-squashed Gaussian: ``a = tanh(z)``, ``z ~ N(action_net(latent), exp(log_std))``.

    One action representation everywhere inside SB3: the latent ``z`` (see ``TanhLatentGaussianDistribution``).
    ``forward`` / ``_predict`` return ``z`` (``mu`` when deterministic), the rollout buffer stores ``z`` and its exact
    ``log pi(tanh(z))``, ``evaluate_actions`` scores the stored ``z``. The squash to the action space happens in
    ``unscale_action``, which SB3 applies to every action leaving the policy because ``squash_output`` is True:
    in ``OnPolicyAlgorithm.collect_rollouts`` (instead of ``np.clip``) and in ``BasePolicy.predict``. So:

    - env / ``predict`` action = ``tanh(z)`` (stochastic) or ``tanh(mu)`` (deterministic), in [-1, 1]; no clipping
      anywhere (float32 ``tanh`` rounds to exactly +-1 only for |z| > ~9, still inside the Box)
    - ``model.rollout_buffer.actions`` holds latent ``z``: the executed action is ``unscale_action(z)``

    ``log_std`` keeps SB3's state-independent parameter and ``log_std_init``. Needs a Box action space with finite
    bounds and ``use_sde=False``. Don't use it with an off-policy algorithm (their ``unscale_action`` input is
    already squashed).
    """

    def __init__(self, observation_space, action_space, *args, **kwargs):
        if not isinstance(action_space, spaces.Box) or not np.all(np.isfinite(action_space.low)) \
                or not np.all(np.isfinite(action_space.high)):
            raise ValueError(f"SquashedGaussianPPOPolicy needs a bounded Box action space, got {action_space}")
        if kwargs.get("use_sde", False):
            raise ValueError("SquashedGaussianPPOPolicy does not support use_sde=True")
        if kwargs.get("squash_output", False):
            raise ValueError("SquashedGaussianPPOPolicy squashes by itself; don't pass squash_output=True")
        super().__init__(observation_space, action_space, *args, **kwargs)
        # Set after ActorCriticPolicy.__init__, which asserts squash_output => use_sde. It is not a constructor
        # parameter of this class (saved as False, set again here on load).
        self._squash_output = True
        self._unit_box = bool(np.all(action_space.low == -1.0) and np.all(action_space.high == 1.0))
        self.nonfinite_log_probs = 0  # numerical-health counter (read and reset by the diagnostics callback)

    def _build(self, lr_schedule):
        if type(self.action_dist) is not DiagGaussianDistribution:
            raise ValueError(f"SquashedGaussianPPOPolicy needs a DiagGaussianDistribution (a Box action space and "
                             f"use_sde=False), got {type(self.action_dist).__name__}")
        self.action_dist = TanhLatentGaussianDistribution(self.action_dist.action_dim)
        super()._build(lr_schedule)

    def evaluate_actions(self, obs, actions):
        """SB3's ``evaluate_actions`` (``actions`` are stored latents); counts non-finite log probabilities
        (they are never replaced: they propagate into the loss)."""
        values, log_prob, entropy = super().evaluate_actions(obs, actions)
        self.nonfinite_log_probs += int((~torch.isfinite(log_prob)).sum())
        return values, log_prob, entropy

    def unscale_action(self, scaled_action):
        """Latent ``z`` -> executed action ``tanh(z)``, mapped linearly to the action space bounds if they aren't
        [-1, 1] (for the [-1, 1] Box it is exactly ``np.tanh(z)``)."""
        squashed = np.tanh(scaled_action)
        return squashed if self._unit_box else super().unscale_action(squashed)

    def executed_action(self, latent):
        """Torch version of ``unscale_action`` for diagnostics: ``tanh(latent)`` (unit Box only)."""
        if not self._unit_box:
            raise NotImplementedError("executed_action is only defined for the [-1, 1] action space")
        return torch.tanh(latent)
