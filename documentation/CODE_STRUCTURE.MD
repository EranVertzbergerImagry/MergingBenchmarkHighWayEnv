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
│   │   └── rollout.py
│   ├── simulation/
│   │   ├── random_spawn_intersection.py
│   │   ├── ego_centric_wrapper.py
│   │   ├── env_factory.py
│   │   └── env.json
│   ├── models/
│   │   ├── models.py
│   │   ├── model_conf.json
│   │   └── checkpoints/               # *.tar stay local (git-ignored); only *.sha256 sidecars are committed
│   │       ├── exp7_reference.tar
│   │       └── exp7_reference.tar.sha256
│   ├── train/
│   │   ├── train.py
│   │   ├── train.json
│   │   └── training_tracker.py
│   ├── evaluate/
│   │   ├── evaluate.py
│   │   ├── evaluate.json
│   │   └── report.py
│   ├── visualize/
│   │   ├── plotting.py
│   │   ├── demo.py
│   │   └── viewer.py
│   └── debug/
│       └── trace.py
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
| `EgoCentricWrapper`: rotates all observations into the ego heading frame, injects the ego's destination direction | `ego_centric_wrapper.py` |
| `make_env(env_cfg, render_mode=None)`: the single env factory used everywhere; `seed_env(env, seed)` | `env_factory.py` |
| Environment parameters: traffic density, duration, rewards, observation, action (`target_speeds [0, 4.5, 9]`), policy / simulation frequency | `env.json` |

### `models/`: the network and its weights.

| Functionality | Location |
|---|---|
| `build_agent(agent_cfg, env)`: rl-agents `DQNAgent` with `EgoAttentionNetwork` | `models.py` |
| `load_checkpoint` / `save_checkpoint` with sha256 sidecar verification, `q_values`, `attention` | `models.py` |
| Architecture: embeddings 9→64→64, 2-head EgoAttention, output MLP 64-64 | `model_conf.json` |
| Reference trained weights (437 KB, local only; the committed `.sha256` verifies the local copy) | `checkpoints/` |

### `train/`: learning.

| Functionality | Location |
|---|---|
| CLI + training loop (rl-agents `Evaluation.train`), seeding of env / `random` / `numpy` / `torch`, warm start, end-of-training evaluation + demo | `train.py` |
| DQN hyper-parameters (γ, replay, target update, batch, optimizer, exploration, device), episodes, seed | `train.json` |
| Per-episode CSV logging (`episodes.csv`) + periodic refresh of the training plot | `training_tracker.py` |

### `evaluate/`: measuring.

| Functionality | Location |
|---|---|
| CLI: evaluate a checkpoint or the random policy on seeded episodes (`seed_base + i`); `--random-spawn`, `--policy-frequency` | `evaluate.py` |
| Overall, per-destination and per-entry statistics; writes `episodes.csv` + `summary.json` | `report.py` |
| Episodes, first seed, number of demo episodes | `evaluate.json` |

### `visualize/`: looking.

| Functionality | Location |
|---|---|
| Training-progress Plotly HTML (reward and length, rolling mean) | `plotting.py` |
| Demo MP4s with attention + Q-value overlay (never deletes existing files) | `demo.py` |
| Live pygame window with attention overlay | `viewer.py` |

### `debug/`: inspecting.

| Functionality | Location |
|---|---|
| Per-step trace of one episode: observation, Q-values, attention weights, action, reward, outcome → table and `.npz` | `trace.py` |

### `common/`: shared plumbing.

| Functionality | Location |
|---|---|
| Load and **deep-merge** `env.json`, `model_conf.json`, `train.json`, `evaluate.json` with `--config` / `--set` overrides (unknown keys rejected); save the resolved config | `config.py` |
| Timestamped, never-reused run directories under `runs/` | `run_dir.py` |
| `episode_outcome(info)` → arrived / crashed / stall; `destination_of(env)`, `entry_of(env)` | `outcomes.py` |
| `run_episode(env, policy, seed)`: the single act/step loop, optional per-step trace | `rollout.py` |

## Dependency rule

```
common  ←  simulation  ←  models  ←  train / evaluate / visualize / debug
```

`simulation` never imports `models` or `train`. `evaluate`, `visualize` and `debug` don't import each other, and none
of them imports `train`. One sanctioned exception: `train` uses `visualize.plotting` for the live training plot, and
its CLI calls `evaluate` and `visualize.demo` after training.

## Third-party code (in `venv/`, not ours)

| Package | Provides | Local changes |
|---|---|---|
| highway-env 1.10.2 | `IntersectionEnv`, IDM traffic, kinematics observation, rendering | none |
| rl-agents @ `84df15e` | `DQNAgent`, `EgoAttentionNetwork`, ε-greedy, replay, `Evaluation` trainer, attention graphics | 4 patches applied by `setup.sh` (gymnasium 1.x, NumPy 2, wrapper-aware graphics) |
| gymnasium 1.2.3, torch 2.10, plotly, pygame, moviepy, tensorboard | infrastructure | none |

## Entry points

```bash
python -m src.train.train            [--episodes N] [--seed S] [--init-from CKPT] [--set key=value ...]
python -m src.evaluate.evaluate      --reference | --checkpoint CKPT | --policy random  [--episodes N] [--random-spawn]
python -m src.visualize.demo         [--checkpoint CKPT] [--episodes N]
python -m src.visualize.viewer       [--checkpoint CKPT]
python -m src.debug.trace            --seed S [--checkpoint CKPT]
pytest                               # fast suite (~2 min)
pytest --run-slow                    # + 1000-episode regression
```

Full option list: [`USAGE.MD`](USAGE.MD).
