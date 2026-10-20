"""Record the golden reference outputs from the LEGACY implementation.

    python tests/golden/record_golden.py [--only NAME ...]

Run this only on the legacy code (or deliberately, after an intended behaviour change). Outputs go to
tests/golden/data/. Needs the reference checkpoint (see tests/conftest.py).
"""
import argparse
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS_DIR))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import conftest  # noqa: E402
import helpers as H  # noqa: E402
from adapters import legacy as impl  # noqa: E402


def load_reference():
    config = H.load_json("reference_config.json")
    config["agent"]["device"] = "cpu"
    expected = (conftest.GOLDEN_DIR / "reference_checkpoint.sha256").read_text().split()[0]
    for path in conftest.CHECKPOINT_CANDIDATES:
        if path.exists() and conftest.sha256_of(path) == expected:
            return config, path
    sys.exit("reference checkpoint not found")


def jsonable_config(env):
    return {k: v for k, v in env.unwrapped.config.items()}


def record_env_config(config, ckpt):
    env_a = impl.make_env(config["env"])
    env_b = impl.make_env_render_path(config["env"])
    H.save_json("env_config.json", {
        "agent_path": jsonable_config(env_a),
        "render_path": jsonable_config(env_b),
        "observation_shape": list(env_a.observation_space.shape),
        "action_n": int(env_a.action_space.n),
    })


def record_env_traces(config, ckpt):
    out = {}
    for spawn in H.SPAWNS:
        env = impl.make_env(H.env_config_for(config, spawn))
        for seed in H.ENV_TRACE_SEEDS:
            trace = impl.run_episode(env, H.scripted_policy(seed), seed, trace=True)
            H.flatten_trace(f"{spawn}/{seed}", trace, out)
        env.close()
    np.savez_compressed(conftest.GOLDEN_DIR / "env_traces.npz", **out)


def record_policy_traces(config, ckpt):
    out = {}
    for spawn, seeds in H.POLICY_TRACE_SEEDS.items():
        env = impl.make_env(H.env_config_for(config, spawn))
        agent = impl.build_agent(config["agent"], env)
        impl.load_checkpoint(agent, ckpt)
        agent.eval()
        for seed in seeds:
            qs = []
            trace = impl.run_episode(env, H.q_recording_policy(impl, agent, qs), seed, trace=True)
            trace["q"] = np.stack(qs)
            H.flatten_trace(f"{spawn}/{seed}", trace, out)
        env.close()
    np.savez_compressed(conftest.GOLDEN_DIR / "policy_traces.npz", **out)


def record_evaluation(config, ckpt):
    env = impl.make_env(config["env"])
    agent = impl.build_agent(config["agent"], env)
    impl.load_checkpoint(agent, ckpt)
    with tempfile.TemporaryDirectory() as tmp:
        rows, summary = impl.evaluate(config["env"], agent, H.EVAL_EPISODES, H.EVAL_SEED_BASE, tmp)
    H.save_json("evaluation_200.json", {"rows": rows, "summary": summary})


def record_random(config, ckpt):
    with tempfile.TemporaryDirectory() as tmp:
        rows, summary = impl.evaluate_random(config["env"], H.RANDOM_EPISODES, H.RANDOM_SEED_BASE, tmp)
    H.save_json("random_100.json", {"rows": rows, "summary": summary})


def record_training(config, ckpt):
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = impl.train(config, tmp, H.TRAIN_EPISODES, H.TRAIN_SEED)
        state = torch.load(run_dir / "checkpoint-final.tar", map_location="cpu", weights_only=False)["state_dict"]
        np.savez_compressed(conftest.GOLDEN_DIR / "train_40_weights.npz",
                            **{k: v.numpy() for k, v in state.items()})
        H.save_json("train_40.json", {"episodes_csv": (run_dir / "episodes.csv").read_text(),
                                      "checkpoints": sorted(p.name for p in run_dir.glob("checkpoint-*.tar"))})


class _DummyVehicle:
    destination_direction = np.zeros(2)


class _DummyEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (15, 9), np.float32)
    action_space = gym.spaces.Discrete(3)
    vehicle = _DummyVehicle()


def random_observations(n, seed=0):
    """Plausible normalised observations: ego in row 0, random presence, unit heading/destination vectors."""
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1, 1, (n, 15, 9)).astype(np.float32)
    obs[:, :, 0] = rng.random((n, 15)) < 0.6
    obs[:, 0, 0] = 1
    for c, s in ((5, 6), (7, 8)):
        a = rng.uniform(-np.pi, np.pi, (n, 15))
        obs[:, :, c], obs[:, :, s] = np.cos(a), np.sin(a)
    obs[obs[:, :, 0] < 0.5] = 0
    dest = rng.uniform(-np.pi, np.pi, n)
    return obs, np.stack([np.cos(dest), np.sin(dest)], axis=1)


def record_wrapper_pairs(config, ckpt):
    obs, dest = random_observations(H.WRAPPER_SAMPLES)
    env = _DummyEnv()
    wrapper = impl.wrap_ego_centric(env)
    outs = []
    for o, d in zip(obs, dest):
        env.vehicle.destination_direction = d
        outs.append(wrapper.observation(o))
    np.savez_compressed(conftest.GOLDEN_DIR / "wrapper_pairs.npz", obs=obs, dest=dest, out=np.stack(outs))


RECORDERS = {f.__name__.removeprefix("record_"): f for f in (
    record_env_config, record_env_traces, record_policy_traces, record_evaluation, record_random,
    record_training, record_wrapper_pairs)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=sorted(RECORDERS))
    args = parser.parse_args()
    config, ckpt = load_reference()
    for name in args.only or RECORDERS:
        print(f"recording {name} ...", flush=True)
        RECORDERS[name](config, ckpt)
    print("done")
