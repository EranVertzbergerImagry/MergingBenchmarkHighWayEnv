"""Config files, deep merge, --set overrides, run dirs, CLI surface."""
import json

import pytest

import helpers as H

# Hyper-parameters the reference model (src/models/checkpoints/exp7_reference.tar) was trained with
TRAINED_AGENT = {
    "__class__": "<class 'rl_agents.agents.deep_q_network.pytorch.DQNAgent'>",
    "gamma": 0.95, "n_steps": 1, "batch_size": 64, "memory_capacity": 15000, "target_update": 512,
    "double": True, "loss_function": "l2", "device": "cuda:best",
    "optimizer": {"type": "ADAM", "lr": 5e-4, "weight_decay": 0, "k": 5},
    "exploration": {"method": "EpsilonGreedy", "tau": 15000, "temperature": 1.0, "final_temperature": 0.05},
}
MLP = {"type": "MultiLayerPerceptron", "layers": [64, 64], "reshape": False}
TRAINED_MODEL = {
    "type": "EgoAttentionNetwork",
    "embedding_layer": {**MLP, "in": 9}, "others_embedding_layer": {**MLP, "in": 9},
    "self_attention_layer": None,
    "attention_layer": {"type": "EgoAttention", "feature_size": 64, "heads": 2},
    "output_layer": MLP,
}


def test_default_config_is_the_trained_reference():
    from src.common.config import load_config
    cfg = load_config()
    trained_env = H.load_json("env_config.json")["agent_path"]
    for key, value in cfg["env"].items():
        if key == "reward_time_scaling":  # optional, added after training; must stay off
            assert value is False
            continue
        if key == "proximity_reward":  # optional reward term added after training; must stay disabled
            assert value["enabled"] is False
            continue
        assert value == trained_env[key], key
    assert {k: v for k, v in cfg["agent"].items() if k != "model"} == TRAINED_AGENT
    assert cfg["agent"]["model"] == TRAINED_MODEL
    assert isinstance(cfg["description"], str) and isinstance(cfg["notes"], str)  # experiment label: free to change
    assert cfg["train"]["episodes"] == 10000
    assert (cfg["evaluate"]["episodes"], cfg["evaluate"]["demo_episodes"]) == (1000, 10)


def test_nested_override_merges_instead_of_replacing(tmp_path):
    from src.common.config import load_config
    override = tmp_path / "o.json"
    override.write_text(json.dumps({"env": {"observation": {"vehicles_count": 10}}}))
    cfg = load_config(override)
    assert cfg["env"]["observation"]["vehicles_count"] == 10
    assert cfg["env"]["observation"]["features"] == load_config()["env"]["observation"]["features"]


def test_set_overrides_parse_json_values():
    from src.common.config import load_config
    cfg = load_config(sets=["env.duration=20", "agent.optimizer.lr=5e-5", "env.spawn_entry=null",
                            "description=fine_tune"])
    assert cfg["env"]["duration"] == 20
    assert cfg["agent"]["optimizer"]["lr"] == pytest.approx(5e-5)
    assert cfg["env"]["spawn_entry"] is None
    assert cfg["description"] == "fine_tune"


def test_unknown_keys_are_rejected(tmp_path):
    from src.common.config import load_config
    with pytest.raises(KeyError):
        load_config(sets=["env.not_a_key=1"])
    override = tmp_path / "o.json"
    override.write_text(json.dumps({"agent": {"gama": 0.9}}))
    with pytest.raises(KeyError):
        load_config(override)


def test_save_config_round_trip(tmp_path):
    from src.common.config import load_config, save_config
    cfg = load_config()
    save_config(cfg, tmp_path / "config.json")
    assert json.loads((tmp_path / "config.json").read_text()) == cfg


def test_run_dir_is_timestamped_and_unique(tmp_path):
    from src.common.run_dir import make_run_dir
    a = make_run_dir("training", "x", root=tmp_path)
    b = make_run_dir("training", "x", root=tmp_path)
    assert a.is_dir() and b.is_dir() and a != b
    assert a.parent == tmp_path / "training" and a.name.endswith("_x")


def test_cli_surface():
    """Removed flags stay removed; evaluate needs exactly one of checkpoint / reference / random policy."""
    from src.evaluate.evaluate import build_parser as eval_parser
    from src.train.train import build_parser as train_parser
    for flag in ("--test-only", "--demo-only", "--evaluation-only", "--recover-from"):
        with pytest.raises(SystemExit):
            train_parser().parse_args([flag])
    with pytest.raises(SystemExit):
        eval_parser().parse_args([])
    assert eval_parser().parse_args(["--policy", "random"]).policy == "random"
    assert eval_parser().parse_args(["--checkpoint", "x.tar"]).checkpoint == "x.tar"
