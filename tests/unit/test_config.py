"""C3, C4, C11: split config files, deep merge, --set overrides, CLI surface."""
import json

import pytest

import helpers as H

pytestmark = pytest.mark.new_only

EXPLICIT_ENV_KEYS = {"action", "policy_frequency", "simulation_frequency"}            # C4
EXPLICIT_AGENT_KEYS = {"optimizer", "double", "loss_function", "device"}              # rl-agents defaults
RL_AGENTS_DEFAULTS = {"optimizer": {"type": "ADAM", "lr": 5e-4, "weight_decay": 0, "k": 5},
                      "double": True, "loss_function": "l2", "device": "cuda:best"}


def test_default_config_reproduces_reference():
    from src.common.config import load_config
    ref, cfg = H.load_json("reference_config.json"), load_config()
    assert cfg["description"] == ref["description"]
    assert {k: cfg["env"][k] for k in ref["env"]} == ref["env"]
    assert set(cfg["env"]) - set(ref["env"]) == EXPLICIT_ENV_KEYS
    legacy_env = H.load_json("env_config.json")["agent_path"]
    for key in EXPLICIT_ENV_KEYS:
        assert cfg["env"][key] == legacy_env[key], key
    assert {k: cfg["agent"][k] for k in ref["agent"]} == ref["agent"]
    assert set(cfg["agent"]) - set(ref["agent"]) == EXPLICIT_AGENT_KEYS
    for key in EXPLICIT_AGENT_KEYS:
        assert cfg["agent"][key] == RL_AGENTS_DEFAULTS[key]
    assert cfg["train"]["episodes"] == ref["train_episodes"]
    assert cfg["evaluate"]["episodes"] == ref["eval_episodes"]
    assert cfg["evaluate"]["demo_episodes"] == ref["demo_episodes"]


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
    """C11: legacy-only flags are gone; evaluate needs a checkpoint or the random policy."""
    from src.evaluate.evaluate import build_parser as eval_parser
    from src.train.train import build_parser as train_parser
    for flag in ("--test-only", "--demo-only", "--evaluation-only", "--recover-from"):
        with pytest.raises(SystemExit):
            train_parser().parse_args([flag])
    with pytest.raises(SystemExit):
        eval_parser().parse_args([])
    assert eval_parser().parse_args(["--policy", "random"]).policy == "random"
    assert eval_parser().parse_args(["--checkpoint", "x.tar"]).checkpoint == "x.tar"
