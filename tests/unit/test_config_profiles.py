"""Algorithm profiles (src/train/algos/*.json): replace action + agent, keep everything else."""
import json

import pytest

import helpers as H
from src.common.config import available_algos, continuous_profiles, load_config


def test_default_and_dqn_are_unchanged():
    assert load_config() == load_config(algo=None) == load_config(algo="dqn")


def test_available_algos():
    assert set(available_algos()) >= {"dqn", "sac", "td3", "ppo_v3", "ppo_v4"}


def test_unknown_algo_raises():
    with pytest.raises(ValueError):
        load_config(algo="a3c")


@pytest.mark.parametrize("algo", H.CONTINUOUS_ALGOS)
def test_profile_replaces_action_and_agent(algo):
    cfg = load_config(algo=algo)
    assert cfg["env"]["action"] == {"type": "ContinuousSpeedAction", "target_speed_range": [0, 9], "clip": True}
    assert cfg["agent"]["algo"] == algo.split("_")[0]  # ppo_v3 is a PPO profile
    assert "exploration" not in cfg["agent"]  # nothing of the DQN agent is merged in
    assert cfg["agent"]["model"] == load_config()["agent"]["model"]
    assert cfg["agent"]["hyperparameters"]["gamma"] == 0.95  # same discount as the DQN
    assert cfg["profile"] == algo
    assert (cfg["description"], cfg["notes"]) == (load_config()["description"], load_config()["notes"])
    assert cfg["train"]["eval_seed_base"] != cfg["evaluate"]["seed_base"]  # dev seeds != final evaluation seeds
    assert cfg["evaluate"] == load_config()["evaluate"]  # same final evaluation as the DQN


@pytest.mark.parametrize("algo", H.CONTINUOUS_ALGOS)
def test_only_the_action_differs_from_the_dqn_env(algo):
    """"Change one variable": everything in the env except the action equals the DQN reference env."""
    dqn_env, env = load_config()["env"], load_config(algo=algo)["env"]
    assert {k: v for k, v in env.items() if k != "action"} == {k: v for k, v in dqn_env.items() if k != "action"}


def test_continuous_profiles_share_action_encoder_and_head():
    cfgs = [load_config(algo=a) for a in H.CONTINUOUS_ALGOS]
    assert all(c["env"]["action"] == cfgs[0]["env"]["action"] for c in cfgs)
    assert all(c["agent"]["model"] == cfgs[0]["agent"]["model"] for c in cfgs)
    assert all(c["agent"]["policy"]["net_arch"] == [64, 64] for c in cfgs)
    assert all(c["agent"]["policy"]["share_features_extractor"] is False for c in cfgs)


def test_description_and_notes_come_only_from_train_json(tmp_path, monkeypatch):
    """One place for the experiment label: train.json (or --set); a profile may not set it."""
    from src.common import config as config_module
    for algo in continuous_profiles():
        assert not {"description", "notes"} & set(config_module._read(config_module.ALGO_DIR / f"{algo}.json")), algo
    cfg = load_config(algo="sac", sets=["description=my label", "notes=constant LR, clipping only"])
    assert (cfg["description"], cfg["notes"]) == ("my label", "constant LR, clipping only")
    assert load_config(sets=["notes=dqn run"])["notes"] == "dqn run"
    profile = config_module._read(config_module.ALGO_DIR / "sac.json")
    for key in ("description", "notes"):
        (tmp_path / f"bad_{key}.json").write_text(json.dumps({**profile, key: "x"}))
    monkeypatch.setattr(config_module, "ALGO_DIR", tmp_path)
    for key in ("description", "notes"):
        with pytest.raises(ValueError, match=key):
            load_config(algo=f"bad_{key}")


def test_slug():
    from src.common.run_dir import slug
    assert slug("Improving PPO") == "Improving_PPO"
    assert slug("lr=1e-4, clip 0.05!") == "lr_1e-4_clip_0.05"
    assert slug("  ") == "run"


def test_set_overrides_apply_after_the_profile():
    cfg = load_config(algo="td3", sets=["agent.action_noise.sigma=0.1", "env.action.target_speed_range=[0,8]"])
    assert cfg["agent"]["action_noise"]["sigma"] == 0.1
    assert cfg["env"]["action"]["target_speed_range"] == [0, 8]
    with pytest.raises(KeyError):
        load_config(algo="sac", sets=["agent.hyperparameters.policy_delay=2"])  # TD3-only key
    with pytest.raises(KeyError):
        load_config(algo="sac", sets=["env.action.target_speeds=[0,9]"])  # discrete key is gone
