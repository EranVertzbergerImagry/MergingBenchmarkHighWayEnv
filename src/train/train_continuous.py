"""Train a continuous target-speed agent (SAC, TD3 or PPO) on the ego-attention encoder.

    python -m src.train.train_continuous --algo sac                       # profile defaults (300k steps, seed 0)
    python -m src.train.train_continuous --algo td3 --seed 3 --steps 500000
    python -m src.train.train_continuous --algo ppo_v3 --n-envs 8 --set agent.hyperparameters.ent_coef=0.01
    python -m src.train.train_continuous --algo ppo_v4 --seed 1          # another PPO profile (agent.algo "ppo")
    python -m src.train.train_continuous --algo ppo_v3 --seed 1          # tanh-squashed Gaussian PPO (experiment 2)
    python -m src.train.train_continuous --algo ppo_v4 --seed 1          # ppo_v3 + state-dependent std (experiment 3)
    python -m src.train.train_continuous --algo sac --init-from runs/training/<run>/checkpoint-final.zip

``--algo`` names a profile: settings come from ``train/algos/<profile>.json`` (see ``common/config.py``); the SB3
algorithm is its ``agent.algo``. ``description`` / ``notes`` come from ``train/train.json``. Each run writes to
``runs/training/<timestamp>_<profile>_<description>_seed-<NN>/`` (or ``--out``):

    config.json             resolved config
    manifest.json           git commit, package versions, device, seed, steps, wall time, eval seeds
    episodes.csv            one row per training episode (outcome, reward components, speed, action statistics)
    eval_curve.csv          deterministic evaluation every train.eval_interval steps on seeds eval_seed_base + i
    ppo_diagnostics.csv     (PPO only) per rollout: action saturation, policy mean / std, epochs run, approx_kl, ...
                            (ppo_v3: + latent / executed-action statistics, actor grad norm, numerical health;
                            ppo_v4: + per-state mu / log_std / std / action quantiles, std on fixed probe states)
    state_probe_std.csv     (ppo_v4 only) per rollout: std(s) on each fixed probe state
    training_progress.html  return / length curves
    tb/                     TensorBoard (SB3 losses, entropy, rolling rates, eval results)
    checkpoint-<steps>.zip, checkpoint-best.zip (best eval return), checkpoint-final.zip (+ .sha256 sidecars)
    evaluation/             final evaluation on config["evaluate"] seeds (default 1000 episodes, seeds 0..999)
    videos/                 demo videos (attention + reference / actual speed), seeds evaluate.seed_base + i

Reproducibility: ``random`` / ``numpy`` / ``torch`` and every env (seed + i) are seeded; a run is reproducible on
the same device. Evaluation during training uses separate envs and doesn't disturb the training RNGs.
"""
import argparse
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.common.config import continuous_profiles, load_config, save_config
from src.common.manifest import write_manifest
from src.common.run_dir import make_run_dir, slug
from src.models.policy_diagnostics import probe_observations
from src.models.ppo_policies import SquashedGaussianPPOPolicy, StateDependentStdSquashedGaussianPPOPolicy
from src.models.sb3_agents import build_sb3_agent, load_sb3_agent
from src.simulation.env_factory import make_env
from src.train.episode_stats import EpisodeStatsWrapper
from src.train.sb3_callbacks import (CheckpointEveryCallback, EpisodeLogCallback, PeriodicEvalCallback,
                                     PPODiagnosticsCallback, SquashedPPODiagnosticsCallback,
                                     StateDependentPPODiagnosticsCallback)
from src.visualize.plotting import generate_training_plot

VEC_ENVS = {"dummy": DummyVecEnv, "subproc": SubprocVecEnv}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ppo_diagnostics_callback(policy, env_cfg, run_dir):
    """The diagnostics callback for a PPO policy, writing ``run_dir/ppo_diagnostics.csv`` (ppo_v4 also
    ``run_dir/state_probe_std.csv``)."""
    run_dir = Path(run_dir)
    if isinstance(policy, StateDependentStdSquashedGaussianPPOPolicy):
        # the probe episodes must not shift the training random stream (v3 and v4 runs stay comparable)
        states = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
        try:
            probe_obs, labels, _ = probe_observations(env_cfg)
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.random.set_rng_state(states[2])
        return StateDependentPPODiagnosticsCallback(run_dir / "ppo_diagnostics.csv", probe_obs, labels,
                                                    run_dir / "state_probe_std.csv")
    if isinstance(policy, SquashedGaussianPPOPolicy):
        return SquashedPPODiagnosticsCallback(run_dir / "ppo_diagnostics.csv")
    return PPODiagnosticsCallback(run_dir / "ppo_diagnostics.csv")


def run_name(config, seed=None):
    """``<profile>_<description>_seed-<NN>``, e.g. ``ppo_v4_Improving_PPO_seed-03`` (description from train.json)."""
    seed = config["train"]["seed"] if seed is None else seed
    return f"{config['profile']}_{slug(config['description'])}_seed-{seed:02d}"


def _make_training_env(env_cfg, single_thread=False):
    if single_thread:  # a SubprocVecEnv worker only steps the simulator: one torch thread is plenty
        torch.set_num_threads(1)
    return Monitor(EpisodeStatsWrapper(make_env(env_cfg)))


def make_training_vec_env(env_cfg, n_envs, vec_env="dummy"):
    """``n_envs`` copies of the env (each wrapped with episode statistics + SB3's Monitor).

    SB3 seeds them with seed, seed + 1, ... at the first reset (``model.set_random_seed``).
    """
    if vec_env not in VEC_ENVS:
        raise ValueError(f"unknown vec_env '{vec_env}', expected one of {sorted(VEC_ENVS)}")
    cls = DummyVecEnv if n_envs == 1 else VEC_ENVS[vec_env]
    return cls([partial(_make_training_env, env_cfg, single_thread=cls is SubprocVecEnv) for _ in range(n_envs)])


def train_continuous(config, run_dir, init_from=None, verbose=0):
    """Train with ``config["agent"]`` / ``config["train"]`` of an algorithm profile; returns ``run_dir``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.json")
    params, agent_cfg = config["train"], config["agent"]
    seed = params["seed"]
    seed_everything(seed)

    env = make_training_vec_env(config["env"], agent_cfg["n_envs"], params["vec_env"])
    if init_from is None:
        agent = build_sb3_agent(agent_cfg, env, seed=seed, tensorboard_log=str(run_dir / "tb"))
    else:
        agent = load_sb3_agent(agent_cfg, init_from, env=env, tensorboard_log=str(run_dir / "tb"))
        agent.model.set_random_seed(seed)
        buffer = Path(init_from).with_name(Path(init_from).name.replace("checkpoint-", "replay_buffer-").replace(".zip", ".pkl"))
        if hasattr(agent.model, "replay_buffer") and buffer.exists():
            agent.model.load_replay_buffer(buffer)  # full resume state: weights + optimizers + replay buffer
            print(f"Replay buffer restored from {buffer} ({agent.model.replay_buffer.size()} transitions)")
        print(f"Warm start from {init_from}")
    agent.train()

    start = time.time()
    manifest = dict(algo=agent_cfg["algo"], profile=config.get("profile"), notes=config.get("notes", ""), seed=seed,
                    device=str(agent.device), n_envs=agent_cfg["n_envs"],
                    total_timesteps=params["total_timesteps"], init_from=str(init_from) if init_from else None,
                    eval_during_training={"episodes": params["eval_episodes"], "seed_base": params["eval_seed_base"]},
                    finished=False)
    write_manifest(run_dir / "manifest.json", **manifest)

    episodes_csv, plot_path = run_dir / "episodes.csv", run_dir / "training_progress.html"
    callbacks = [
        EpisodeLogCallback(episodes_csv, plot_path, config["description"], params["plot_interval"], start_time=start),
        PeriodicEvalCallback(config["env"], run_dir / "eval_curve.csv", params["eval_interval"],
                             params["eval_episodes"], params["eval_seed_base"], run_dir / "checkpoint-best.zip",
                             start_time=start, verbose=1),
        CheckpointEveryCallback(run_dir, params["checkpoint_interval"]),
    ]
    if agent_cfg["algo"] == "ppo":
        callbacks.append(ppo_diagnostics_callback(agent.model.policy, config["env"], run_dir))
    callbacks = CallbackList(callbacks)
    print(f"=== Training {agent_cfg['algo'].upper()} for {params['total_timesteps']} steps, seed {seed}, "
          f"{agent_cfg['n_envs']} env(s), device {agent.device} -> {run_dir}")
    if config.get("notes"):
        print(f"    notes: {config['notes']}")
    agent.model.learn(total_timesteps=params["total_timesteps"], callback=callbacks, tb_log_name="run",
                      reset_num_timesteps=init_from is None, progress_bar=False)
    agent.save(run_dir / "checkpoint-final.zip")
    if hasattr(agent.model, "replay_buffer"):  # off-policy (SAC / TD3): keep the buffer so a run can be continued
        agent.model.save_replay_buffer(run_dir / "replay_buffer-final.pkl")
    env.close()

    wall_time = time.time() - start
    write_manifest(run_dir / "manifest.json", **dict(manifest, finished=True, wall_time_s=round(wall_time, 1),
                                                    timesteps=int(agent.model.num_timesteps)))
    if episodes_csv.stat().st_size and len(episodes_csv.read_text().splitlines()) > 1:
        generate_training_plot(episodes_csv, plot_path, description=config["description"])
    print(f"=== Done in {wall_time / 60:.1f} min ({agent.model.num_timesteps} steps)")
    return run_dir


def build_parser():
    parser = argparse.ArgumentParser(description="Train a continuous target-speed agent (SAC / TD3 / PPO)")
    parser.add_argument("--algo", required=True, choices=continuous_profiles(),
                        help="algorithm profile (train/algos/<profile>.json), e.g. sac, td3, ppo_v3, ppo_v4")
    parser.add_argument("--config", help="JSON file with overrides of the resolved config")
    parser.add_argument("--set", action="append", default=[], metavar="KEY.PATH=VALUE",
                        help="override one config value, e.g. --set agent.hyperparameters.gamma=0.99 (repeatable)")
    parser.add_argument("--steps", type=int, help="total environment steps (train.total_timesteps)")
    parser.add_argument("--seed", type=int, help="random seed (train.seed)")
    parser.add_argument("--n-envs", type=int, help="number of parallel envs (agent.n_envs)")
    parser.add_argument("--device", help="torch device for SB3: auto, cpu, cuda (agent.device)")
    parser.add_argument("--torch-threads", type=int, help="limit torch CPU threads (useful for parallel runs)")
    parser.add_argument("--init-from", help="warm-start from this checkpoint (.zip of the same algorithm)")
    parser.add_argument("--out", help="run directory (default: runs/training/<timestamp>_<algo>_..._seed-<NN>)")
    parser.add_argument("--no-evaluate", action="store_true", help="skip the evaluation after training")
    parser.add_argument("--no-demo", action="store_true", help="skip the demo videos after training")
    return parser


def resolve_config(args):
    config = load_config(args.config, args.set, algo=args.algo)
    if args.steps is not None:
        config["train"]["total_timesteps"] = args.steps
    if args.seed is not None:
        config["train"]["seed"] = args.seed
    if args.n_envs is not None:
        config["agent"]["n_envs"] = args.n_envs
    if args.device is not None:
        config["agent"]["device"] = args.device
    return config


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = resolve_config(args)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    run_dir = Path(args.out) if args.out else make_run_dir("training", run_name(config))
    train_continuous(config, run_dir, args.init_from)
    if config["train"]["evaluate_on_end"] and not args.no_evaluate:
        from src.evaluate.evaluate import evaluate_checkpoint
        evaluate_checkpoint(config, run_dir / "checkpoint-final.zip", run_dir / "evaluation")
    if config["train"]["demo_on_end"] and not args.no_demo:
        from src.visualize.demo import demo_checkpoint
        demo_checkpoint(config, run_dir / "checkpoint-final.zip", run_dir / "videos",
                        seed_base=config["evaluate"]["seed_base"])
    return run_dir


if __name__ == "__main__":
    main()
