"""Configuration: four JSON files merged into one resolved dict.

    simulation/env.json      -> config["env"]             environment (highway-env config)
    models/model_conf.json   -> config["agent"]["model"]  network architecture
    train/train.json         -> config["description"], config["agent"] (DQN hyper-parameters), config["train"]
    evaluate/evaluate.json   -> config["evaluate"]

Algorithm profiles (``train/algos/<algo>.json``, e.g. ``sac``, ``td3``, ``ppo``) switch to a continuous-action
agent. A profile *replaces* ``config["env"]["action"]`` (with its ``env_action``), ``config["agent"]`` (keeping
``agent["model"]`` from ``model_conf.json``), ``config["train"]`` (training-run settings: steps, seed, evaluation
during training) and ``config["description"]``. Everything else, in particular the rest of
the env, stays as in the default files. ``algo=None`` or ``"dqn"`` gives the default (DQN) config unchanged.

Overrides (an override file and/or ``--set key.path=value``) are deep-merged into the resolved dict, after the profile,
and may only change keys that already exist, so typos fail loudly. To add a key, add it to the JSON file.
"""
import copy
import json
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
CONFIG_FILES = {
    "env": PACKAGE_DIR / "simulation" / "env.json",
    "model": PACKAGE_DIR / "models" / "model_conf.json",
    "train": PACKAGE_DIR / "train" / "train.json",
    "evaluate": PACKAGE_DIR / "evaluate" / "evaluate.json",
}
ALGO_DIR = PACKAGE_DIR / "train" / "algos"
DEFAULT_ALGO = "dqn"


def _read(path):
    with open(path) as f:
        return json.load(f)


def default_config():
    train = _read(CONFIG_FILES["train"])
    agent = train.pop("agent")
    agent["model"] = _read(CONFIG_FILES["model"])
    return {
        "description": train.pop("description"),
        "env": _read(CONFIG_FILES["env"]),
        "agent": agent,
        "train": train,
        "evaluate": _read(CONFIG_FILES["evaluate"]),
    }


def available_algos():
    """Algorithms with a profile, plus the default DQN."""
    return sorted({DEFAULT_ALGO, *(p.stem for p in ALGO_DIR.glob("*.json"))})


def apply_algo_profile(config, algo):
    """Return ``config`` switched to the ``algo`` profile (see module docstring). ``None`` / ``"dqn"``: unchanged."""
    if algo is None or algo == DEFAULT_ALGO:
        return config
    path = ALGO_DIR / f"{algo}.json"
    if not path.exists():
        raise ValueError(f"unknown algo '{algo}', expected one of {available_algos()}")
    profile = _read(path)
    config = copy.deepcopy(config)
    config["description"] = profile["description"]
    config["env"]["action"] = profile["env_action"]
    config["agent"] = {**profile["agent"], "model": config["agent"]["model"]}
    config["train"] = profile["train"]
    return config


def deep_merge(base, override, _path=""):
    """Return ``base`` updated recursively with ``override``. Unknown keys raise ``KeyError``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key not in merged:
            raise KeyError(f"unknown config key '{_path}{key}'")
        if isinstance(value, dict) and isinstance(merged[key], dict):
            merged[key] = deep_merge(merged[key], value, f"{_path}{key}.")
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_set(expr):
    """``"env.duration=20"`` -> ``{"env": {"duration": 20}}``. Values are JSON (``null``, ``5e-5``, ``[1,2]``);
    anything that is not valid JSON is taken as a string."""
    path, sep, raw = expr.partition("=")
    if not sep or not path:
        raise ValueError(f"expected KEY.PATH=VALUE, got '{expr}'")
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    for key in reversed(path.split(".")):
        value = {key: value}
    return value


def load_config(override_file=None, sets=(), algo=None):
    config = apply_algo_profile(default_config(), algo)
    if override_file is not None:
        config = deep_merge(config, _read(override_file))
    for expr in sets:
        config = deep_merge(config, parse_set(expr))
    return config


def save_config(config, path):
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
