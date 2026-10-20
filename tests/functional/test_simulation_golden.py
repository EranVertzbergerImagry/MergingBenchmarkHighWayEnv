"""FT-1, FT-2: environment contract and golden environment traces (scripted actions, no model)."""
import numpy as np
import pytest

import helpers as H

EGO_CANONICAL = {1: 0.0, 2: 0.0, 5: 1.0, 6: 0.0}  # x, y, cos_h, sin_h of the ego row


@pytest.mark.parametrize("spawn", H.SPAWNS)
def test_env_contract(impl, ref_config, spawn):
    env = impl.make_env(H.env_config_for(ref_config, spawn))
    assert env.observation_space.shape == (15, 9)
    assert env.action_space.n == 3
    for seed in range(5):
        result = impl.run_episode(env, H.scripted_policy(seed), seed, trace=True)
        assert result["obs"].shape[1:] == (15, 9)
        for col, value in EGO_CANONICAL.items():
            np.testing.assert_allclose(result["obs"][:, 0, col], value, atol=1e-6)
        assert 1 <= result["steps"] <= ref_config["env"]["duration"]
        assert result["outcome"] in {"arrived", "crashed", "stall"}
        assert result["destination"] in {"o0", "o1", "o2", "o3"}
    env.close()


@pytest.mark.parametrize("spawn", H.SPAWNS)
def test_golden_env_traces(impl, ref_config, spawn):
    golden = H.load_npz("env_traces.npz")
    env = impl.make_env(H.env_config_for(ref_config, spawn))
    for seed in H.ENV_TRACE_SEEDS:
        trace = impl.run_episode(env, H.scripted_policy(seed), seed, trace=True)
        H.assert_trace_equal(golden, f"{spawn}/{seed}", trace)
    env.close()
