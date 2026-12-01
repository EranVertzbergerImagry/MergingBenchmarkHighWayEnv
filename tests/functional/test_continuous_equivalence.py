"""The continuous target-speed action changes only the action interface.

Replaying the DQN's discrete target speeds (0 / 4.5 / 9 m/s, i.e. u = -1 / 0 / +1) through the continuous action
reproduces the discrete episodes bit for bit in dense traffic: same observations, rewards, terminations, outcomes.
"""
import numpy as np

import helpers as H
from src.simulation.env_factory import make_env


def test_continuous_action_reproduces_discrete_episodes(ref_config):
    discrete = make_env(ref_config["env"])
    continuous = make_env(H.continuous_test_config("sac")["env"])
    for seed in H.EQUIVALENCE_SEEDS:
        policy = H.scripted_policy(seed)
        obs_d, _ = discrete.reset(seed=seed)
        obs_c, _ = continuous.reset(seed=seed)
        np.testing.assert_array_equal(obs_d, obs_c, err_msg=f"seed {seed} reset")
        done, step = False, 0
        while not done:
            obs_d, r_d, term_d, trunc_d, info_d = discrete.step(policy(obs_d))
            u = discrete.unwrapped.vehicle.target_speed / 4.5 - 1.0  # 0 / 4.5 / 9 m/s -> -1 / 0 / +1
            obs_c, r_c, term_c, trunc_c, info_c = continuous.step(np.array([u], dtype=np.float32))
            step += 1
            msg = f"seed {seed} step {step}"
            np.testing.assert_array_equal(obs_d, obs_c, err_msg=msg)
            assert (r_d, term_d, trunc_d, info_d["crashed"]) == (r_c, term_c, trunc_c, info_c["crashed"]), msg
            done = term_d or trunc_d
    discrete.close()
    continuous.close()
