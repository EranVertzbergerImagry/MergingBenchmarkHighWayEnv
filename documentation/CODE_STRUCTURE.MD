# Code Structure

What is implemented where. How to run things: [`USAGE.MD`](USAGE.MD). How to test: [`TESTING.MD`](TESTING.MD).

## Layout

```
ExperimentingWithHighwayEnv/
├── venv/                              # git-ignored; created by setup.sh
├── src/                               # the package, imported as `src` (pip install -e .)
│   ├── __init__.py                    # registers the gym env id on import
│   ├── common/                        # shared plumbing, no RL logic
│   │   ├── config.py
│   │   ├── run_dir.py
│   │   ├── outcomes.py
│   │   ├── rollout.py
│   │   ├── manifest.py
│   │   └── rewards/
│   │       └── intersection_reward.py
│   ├── simulation/
│   │   ├── random_spawn_intersection.py
│   │   ├── modular_reward_intersection.py
│   │   ├── ego_centric_wrapper.py
│   │   ├── continuous_action.py
│   │   ├── env_factory.py
│   │   └── env.json
│   ├── models/
│   │   ├── models.py
│   │   ├── encoder.py
│   │   ├── sb3_agents.py
│   │   ├── ppo_policies.py
│   │   ├── policy_diagnostics.py
│   │   ├── model_conf.json
│   │   └── checkpoints/               # *.tar stay local (git-ignored); only *.sha256 sidecars are committed
│   │       ├── exp7_reference.tar
│   │       └── exp7_reference.tar.sha256
│   ├── train/
│   │   ├── train.py
│   │   ├── train_continuous.py
│   │   ├── run_matrix.py
│   │   ├── episode_stats.py
│   │   ├── sb3_callbacks.py
│   │   ├── algos/                     # sac.json, td3.json, ppo_v3.json, ppo_v4.json: continuous-action profiles
│   │   ├── train.json
│   │   └── training_tracker.py
│   ├── evaluate/
│   │   ├── evaluate.py
│   │   ├── evaluate.json
│   │   ├── report.py
│   │   ├── behaviour.py
│   │   └── step1_report.py
│   ├── visualize/
│   │   ├── plotting.py
│   │   ├── demo.py
│   │   ├── overlay.py
│   │   └── viewer.py
│   └── debug/
│       ├── trace.py
│       ├── architecture_audit.py
│       └── std_probe.py
├── tests/                             # see TESTING.MD
│   ├── conftest.py                    # fixtures (config, reference checkpoint), markers (slow, display)
│   ├── adapters/new.py                # thin test API over src
│   ├── unit/
│   ├── functional/
│   └── golden/                        # record_golden.py + data/ (reference outputs)
├── runs/                              # git-ignored; every train / evaluate / demo output goes here
├── documentation/
│   ├── CODE_STRUCTURE.MD              # this file
│   ├── USAGE.MD                       # all commands, options, recipes
│   ├── TESTING.MD                     # how to run the tests
│   ├── archive/
│   │   └── HighLevelDepiction.md      # history of experiments 1–10 (+ its clips)
│   └── performance_documentation/
│       ├── RESULTS.MD                 # reference model vs random policy
│       └── *.mp4, *.csv
├── .gitignore
├── CLAUDE.md
├── README.md
├── pyproject.toml                     # package metadata, pytest config
├── requirements.txt                   # pinned, incl. rl-agents@84df15e, pytest
└── setup.sh                           # all installs: venv, pinned deps, rl-agents + its 4 patches, pip install -e ., smoke test
```

## Responsibilities

### `simulation/`: the world. No knowledge of agents or training.

| Functionality | Location |
|---|---|
| `RandomSpawnIntersectionEnv`: ego entry arm 0–3 or random, random destination among the other three exits, IDM traffic; registers `intersection-random-spawn-v0` | `random_spawn_intersection.py` |
| `ModularRewardIntersectionEnv`: subclass of the above whose per-vehicle reward comes from `common/rewards` (same values as the baseline, parity-tested); registers `intersection-random-spawn-modular-reward-v0`; adds `info["reward_terms"]` | `modular_reward_intersection.py` |
| `EgoCentricWrapper`: rotates all observations into the ego heading frame, injects the ego's destination direction | `ego_centric_wrapper.py` |
| `ContinuousSpeedAction`: action `u ∈ [−1, 1]` → target speed `lmap(u, [−1, 1], [0, 9])`; `ContinuousSpeedVehicle` (an `MDPVehicle`, so `RegulatedRoad` never auto-yields it) tracks it with the DQN's controller. Selected by `action.type = "ContinuousSpeedAction"` in `RandomSpawnIntersectionEnv.define_spaces()` | `continuous_action.py` |
| `make_env(env_cfg, render_mode=None)`: the single env factory used everywhere; `seed_env(env, seed)` | `env_factory.py` |
| Environment parameters: traffic density, duration, rewards, observation, action (`target_speeds [0, 4.5, 9]`), policy / simulation frequency | `env.json` |

### `models/`: the network and its weights.

| Functionality | Location |
|---|---|
| `build_agent(agent_cfg, env)`: rl-agents `DQNAgent` with `EgoAttentionNetwork` | `models.py` |
| `load_checkpoint` / `save_checkpoint` with sha256 sidecar verification, `q_values`, `attention` | `models.py` |
| `load_policy(agent_cfg, path, env)`: `.tar` → DQN, `.zip` → SB3 agent | `models.py` |
| `EgoAttentionExtractor`: the DQN's ego-attention trunk (without its output MLP) as an SB3 feature extractor; `load_dqn_trunk` | `encoder.py` |
| `build_sb3_agent` / `load_sb3_agent` (SAC, TD3, PPO with separate encoders for actor and critics, heads `[64, 64]`; optional `policy_class` and linear learning-rate schedule); `ContinuousAgent` with the DQN's `act` / `eval` interface, `.zip` + sha256 sidecar | `sb3_agents.py` |
| `SquashedGaussianPPOPolicy` + `TanhLatentGaussianDistribution`: PPO with a tanh-squashed Gaussian, latent stored in the rollout buffer (profile `ppo_v3`) | `ppo_policies.py` |
| `StateDependentStdSquashedGaussianPPOPolicy`: PPO v3 with a state-dependent std head `log_std(s)` (clamped), no state-independent `log_std` (profile `ppo_v4`) | `ppo_policies.py` |
| Per-observation `mu` / `log_std` / `std` / action statistics of squashed PPO policies; fixed probe observations from scripted episodes | `policy_diagnostics.py` |
| Architecture: embeddings 9→64→64, 2-head EgoAttention, output MLP 64-64 | `model_conf.json` |
| Reference trained weights (437 KB, local only; the committed `.sha256` verifies the local copy) | `checkpoints/` |

### `train/`: learning.

| Functionality | Location |
|---|---|
| CLI + training loop (rl-agents `Evaluation.train`), seeding of env / `random` / `numpy` / `torch`, warm start, end-of-training evaluation + demo | `train.py` |
| Experiment label for every run (`description`: output folder names, `notes`: what it tests); DQN hyper-parameters (γ, replay, target update, batch, optimizer, exploration, device), episodes, seed | `train.json` |
| Per-episode CSV logging (`episodes.csv`) + periodic refresh of the training plot | `training_tracker.py` |
| CLI + SB3 training loop for SAC / TD3 / PPO: seeding, vectorized envs, warm start, manifest, end-of-training evaluation | `train_continuous.py` |
| Profiles: continuous action, SB3 hyper-parameters, training-run settings (`load_config(algo=<profile>)`; the SB3 algorithm is `agent.algo`; no `description` / `notes`, those are only in `train.json`) | `algos/*.json` |
| `EpisodeStatsWrapper`: per-episode outcome, reward components, speed and action statistics in `info` (works in subprocess envs) | `episode_stats.py` |
| SB3 callbacks: `episodes.csv`, periodic deterministic evaluation (`eval_curve.csv`, best checkpoint), periodic checkpoints, PPO diagnostics (`ppo_diagnostics.csv`; ppo_v4 also `state_probe_std.csv`) | `sb3_callbacks.py` |
| Parallel {profile} × {seed} training runs, resumable, summary over seeds | `run_matrix.py` |

### `evaluate/`: measuring.

| Functionality | Location |
|---|---|
| CLI: evaluate a checkpoint or the random policy on seeded episodes (`seed_base + i`); `--random-spawn`, `--policy-frequency` | `evaluate.py` |
| Overall, per-destination and per-entry statistics; writes `episodes.csv` + `summary.json` | `report.py` |
| Behaviour metrics: reference-speed choices, continuity, 15 Hz acceleration / jerk, time to arrive | `behaviour.py` |
| Step-1 comparison data and figures (DQN vs SAC / TD3 / PPO) from a `run_matrix` folder | `step1_report.py` |
| Episodes, first seed, number of demo episodes | `evaluate.json` |

### `visualize/`: looking.

| Functionality | Location |
|---|---|
| Training-progress Plotly HTML (reward and length, rolling mean) | `plotting.py` |
| Demo MP4s with attention + agent panel (never deletes existing files); DQN `.tar` or SB3 `.zip` | `demo.py` |
| Attention overlay (observation rows mapped back to vehicles by inverting the ego-centric transform), DQN Q-value strips, `SpeedPanel` (reference vs actual speed over time) for continuous agents | `overlay.py` |
| `EpisodeVisualizationTrace`, `discounted_returns`, `collect_trace` (trace pass), `check_replay`: per-decision rewards / weighted terms and realized return-to-go for the demo videos | `reward_trace.py` |
| `RewardPanel` (continuous terms, total reward, `G_t`, event markers; symmetric-log axis) and `CombinedTimelinePanel` (speed above reward, one time axis) | `reward_panel.py` |
| `TimeAxis`: the shared time-to-pixel mapping of the stacked panels | `timeline.py` |
| Live pygame window with attention overlay | `viewer.py` |

### `debug/`: inspecting.

| Functionality | Location |
|---|---|
| Per-step trace of one episode: observation, Q-values, attention weights, action, reward, outcome → table and `.npz` | `trace.py` |
| Parameter counts of instantiated PPO v3 / v4 / SAC models (actor, critic, encoders, unique trainable, SAC target) | `architecture_audit.py` |
| `mu(s)` / `std(s)` of a ppo_v3 / ppo_v4 checkpoint on fixed probe states and over evaluation episodes | `std_probe.py` |

### `common/`: shared plumbing.

| Functionality | Location |
|---|---|
| `manifest.json`: git commit / dirty flag, package versions, run metadata | `manifest.py` |
| Load and **deep-merge** `env.json`, `model_conf.json`, `train.json`, `evaluate.json` with `--config` / `--set` overrides (unknown keys rejected); save the resolved config | `config.py` |
| Timestamped, never-reused run directories under `runs/` | `run_dir.py` |
| `episode_outcome(info)` → arrived / crashed / stall; `destination_of(env)`, `entry_of(env)` | `outcomes.py` |
| `run_episode(env, policy, seed)`: the single act/step loop, optional per-step trace | `rollout.py` |
| `compute_reward(VehicleSnapshot, RewardConfig)`: pure calculator reproducing highway-env 1.10.2 `IntersectionEnv._agent_reward` (speed-range + collision + arrival; arrival overrides the sum, off-road zeroes it, optional normalisation). Returns the total plus raw / weighted terms and formula stages. Reads the existing `env.*_reward` keys. No simulator, SB3 or policy imports | `rewards/intersection_reward.py` |
| Optional proximity penalty (closing speed projected on the centre line × exp(−clearance/d0), min over vehicles, exact rectangle clearance) and its config; pure. `1/frequency` scaling of per-step terms is in `compute_reward`. See `documentation/REWARDS.MD` | `rewards/proximity_reward.py` |
| Figures for `REWARDS.MD` (`python -m src.visualize.reward_figures`) | `visualize/reward_figures.py` |

## Dependency rule

```
common  ←  simulation  ←  models  ←  train / evaluate / visualize / debug
```

`simulation` never imports `models` or `train`. `evaluate`, `visualize` and `debug` don't import each other, and none
of them imports `train`. One sanctioned exception: `train` uses `visualize.plotting` for the live training plot, and
its CLI calls `evaluate` and `visualize.demo` after training. `train.sb3_callbacks` also uses `evaluate`
(`run_evaluation`, `summarize`) for the periodic evaluation during training, so it measures exactly like `evaluate`.

## Third-party code (in `venv/`, not ours)

| Package | Provides | Local changes |
|---|---|---|
| highway-env 1.10.2 | `IntersectionEnv`, IDM traffic, kinematics observation, rendering | none |
| stable-baselines3 2.7.1 | SAC, TD3, PPO, vectorized envs, callbacks | none |
| rl-agents @ `84df15e` | `DQNAgent`, `EgoAttentionNetwork`, ε-greedy, replay, `Evaluation` trainer, attention graphics | 4 patches applied by `setup.sh` (gymnasium 1.x, NumPy 2, wrapper-aware graphics) |
| gymnasium 1.2.3, torch 2.10, plotly, pygame, moviepy, tensorboard | infrastructure | none |

## Entry points

```bash
python -m src.train.train            [--episodes N] [--seed S] [--init-from CKPT] [--set key=value ...]
python -m src.train.train_continuous --algo sac|td3|ppo_v3|ppo_v4 [--steps N] [--seed S] [--set key=value ...]
python -m src.train.run_matrix       --algos sac td3 ppo_v3 --seeds 1-5 [--steps N] [--max-parallel K] | --resume DIR
python -m src.evaluate.evaluate      --reference | --checkpoint CKPT(.tar|.zip) | --policy random  [--algo A] [--episodes N] [--random-spawn]
python -m src.visualize.demo         [--checkpoint CKPT] [--episodes N]
python -m src.visualize.viewer       [--checkpoint CKPT]
python -m src.debug.trace            --seed S [--checkpoint CKPT]
python -m src.debug.architecture_audit [--algos ppo_v3 ppo_v4 sac] [--json FILE]
python -m src.debug.std_probe        --algo ppo_v4 --checkpoint CKPT.zip [--episodes N]
pytest                               # fast suite (~4–5 min)
pytest --run-slow                    # + 1000-episode regression
```

Full option list: [`USAGE.MD`](USAGE.MD).
