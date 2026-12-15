"""PPO policies with a different action parameterization than SB3's default ``MlpPolicy``.

``BoundedMeanPolicy`` (profile ``ppo_v2``, experiment 1 of the PPO stabilization): the Gaussian mean is
``tanh(action_net(latent))``, so it always lies in the action space [-1, 1].

``SquashedGaussianPPOPolicy`` (profile ``ppo_v3``, experiment 2): a correctly squashed Gaussian. The latent
``z ~ N(mu, sigma)`` has an unbounded mean ``mu = action_net(latent)``; the executed action is ``a = tanh(z)``, and
log probabilities are those of ``a`` (change of variables, tanh Jacobian included).

``StateDependentStdSquashedGaussianPPOPolicy`` (profile ``ppo_v4``): PPO v3 with a state-dependent standard deviation
``sigma(s) = exp(clamp(log_std_net(latent), low, high))`` instead of SB3's state-independent ``log_std`` parameter.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution, sum_independent_dims
from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy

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


class StateDependentStdSquashedGaussianPPOPolicy(SquashedGaussianPPOPolicy):
    """``SquashedGaussianPPOPolicy`` (PPO v3) with a state-dependent standard deviation (profile ``ppo_v4``)::

        mu(s)      = action_net(latent_pi(s))                            (unchanged: same layer, same init as v3)
        log_std(s) = clamp(log_std_net(latent_pi(s)), *log_std_bounds)   (new linear head, one output per action dim)
        z ~ N(mu(s), exp(log_std(s))),  a = tanh(z)

    Everything else is inherited from PPO v3: ``TanhLatentGaussianDistribution`` (latent ``z`` stored in the rollout
    buffer, change-of-variables log probability with the stable tanh Jacobian), the squash in ``unscale_action``,
    deterministic action ``tanh(mu(s))``. Every SB3 path that builds the action distribution (``forward``,
    ``evaluate_actions``, ``get_distribution`` and through it ``_predict`` / ``predict``) goes through
    ``_get_action_dist_from_latent``, overridden here, so they all use the same state-dependent distribution.

    SB3's state-independent ``log_std`` parameter is deleted after ``ActorCriticPolicy._build`` (the policy has no
    ``log_std`` attribute): it is not in the optimizer, the state dict or any execution path. So SB3 logs no
    ``train/std``; ``StateDependentPPODiagnosticsCallback`` reports the state-dependent std instead.

    ``log_std_net`` starts with zero weights and bias ``log_std_init`` (-1.0 in ppo_v4, as ppo_v3's ``log_std``), so
    at initialization ``log_std(s) = log_std_init`` for every state. It is created without drawing random numbers:
    built with the same seed, a v4 policy has the same encoder / MLP / ``action_net`` / ``value_net`` weights as a v3
    policy and the training run continues on the same random stream, i.e. v3 and v4 start from the same policy.

    ``torch.clamp`` has zero gradient outside the bounds (as in SB3's SAC actor); the bounds only guard against
    numerical pathologies and should rarely be active (the diagnostics report how often).
    """

    def __init__(self, observation_space, action_space, *args, log_std_bounds=(-5.0, 2.0), **kwargs):
        low, high = (float(b) for b in log_std_bounds)
        if not low < high:
            raise ValueError(f"log_std_bounds must be (low, high) with low < high, got {log_std_bounds}")
        self.log_std_bounds = (low, high)  # needed by _build, which ActorCriticPolicy.__init__ calls
        super().__init__(observation_space, action_space, *args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)  # encoders, MLPs, action_net, value_net, ortho init: exactly as PPO v3
        # the state-independent parameter: must not be used or optimized. Deleted, not set to None: PPO.train logs
        # train/std only ``if hasattr(self.policy, "log_std")`` (the diagnostics report the state-dependent std)
        del self.log_std
        latent_dim_pi = self.mlp_extractor.latent_dim_pi
        # skip_init: no random numbers drawn (the weights are set right below), keeps the RNG stream of PPO v3
        self.log_std_net = torch.nn.utils.skip_init(torch.nn.Linear, latent_dim_pi, self.action_dist.action_dim)
        with torch.no_grad():
            self.log_std_net.weight.zero_()
            self.log_std_net.bias.fill_(self.log_std_init)
        # the optimizer of ActorCriticPolicy._build holds the removed log_std and lacks log_std_net
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data["log_std_bounds"] = self.log_std_bounds
        return data

    def latent_log_std(self, latent_pi):
        """Clamped ``log_std(s)`` from the actor latent, shape (batch, action_dim)."""
        return torch.clamp(self.log_std_net(latent_pi), *self.log_std_bounds)

    def _get_action_dist_from_latent(self, latent_pi):
        return self.action_dist.proba_distribution(self.action_net(latent_pi), self.latent_log_std(latent_pi))

    @torch.no_grad()
    def distribution_params(self, obs):
        """``(mu, unclamped log_std, clamped log_std)`` of the actor for a batch of observations (diagnostics)."""
        features = BasePolicy.extract_features(self, obs, self.pi_features_extractor)  # actor encoder only
        latent_pi = self.mlp_extractor.forward_actor(features)
        raw = self.log_std_net(latent_pi)
        return self.action_net(latent_pi), raw, torch.clamp(raw, *self.log_std_bounds)
