# Code Structure

> **Status: PROPOSED, pending approval.** This describes the target layout after migration. The current (legacy)
> layout is mapped in [`code_mapping.MD`](code_mapping.MD). Each new location is traced back to its legacy source.

## Layout

```
ExperimentingWithHighwayEnv/
├── venv/                              # git-ignored; created by setup.sh
├── src/                               # the package, imported as `src` (pip install -e .)
│   ├── __init__.py                    # registers gym env id on import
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
│   │   └── checkpoints/               # git-ignored: *.tar stay local; only exp7_reference.tar.sha256 is committed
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
├── tests/                             # kept or removed after migration: see MIGRATION_PLAN §5
│   ├── conftest.py                    # --impl legacy|new adapter, fixtures, markers (slow, display)
│   ├── adapters/                      # legacy.py / new.py: same API over both code bases
│   ├── unit/
│   ├── functional/
│   └── golden/                        # outputs recorded from the LEGACY code (ground truth)
├── runs/                              # git-ignored; every train/evaluate/demo output goes here
├── documentation/
│   ├── CODE_STRUCTURE.MD              # this file
│   ├── code_mapping.MD                # legacy mapping (kept for traceability)
│   ├── archive/
│   │   └── HighLevelDepiction.md      # history of experiments 1–10 (+ its clips)
│   └── performance_documentation/
│       ├── RESULTS.MD
│       └── *.mp4, *.csv
├── .gitignore
├── CLAUDE.md
├── README.md
├── pyproject.toml                     # package metadata, pytest config
├── requirements.txt                   # pinned, incl. rl-agents@84df15e, pytest
└── setup.sh                           # all installs: venv, pinned deps, rl-agents + its 4 patches, pip install -e ., smoke test
```

## Responsibilities: what is implemented where

### `simulation/`: the world. No knowledge of agents or training.

| Functionality | Location | Legacy source |
|---|---|---|
| `RandomSpawnIntersectionEnv` (spawn entry 0–3/random, random destination, traffic population); registers `intersection-random-spawn-v0` | `random_spawn_intersection.py` | `exp7/src/random_spawn_intersection.py` (minus the unreachable wrong-destination reward) |
| `EgoCentricWrapper` (ego-frame rotation, destination injection) | `ego_centric_wrapper.py` | `exp7/src/ego_centric_wrapper.py` |
| `make_env(env_cfg, render_mode=None)`: the **single** env factory used by train, evaluate, visualize | `env_factory.py` | `train.py: make_env` + `make_env_for_rendering` |
| Environment parameters (traffic density, duration, rewards, observation, **explicit** action + policy frequency) | `env.json` | `default_config.json["env"]` + implicit highway-env defaults made explicit |

### `models/`: the network and its weights.

| Functionality | Location | Legacy source |
|---|---|---|
| `build_agent(model_cfg, train_cfg, env)`: builds rl-agents `DQNAgent` with `EgoAttentionNetwork` | `models.py` | `train.py: load_agent(...)` |
| `load_checkpoint(agent, path)` with sha256 check | `models.py` | `train.py: agent.load` |
| Architecture (embeddings 9→64→64, 2-head EgoAttention, output MLP 64-64) | `model_conf.json` | `default_config.json["agent"]["model"]` |
| Reference trained weights (437 KB, **local only, not committed**; the committed `.sha256` verifies the local copy) | `checkpoints/` | `exp7/data/runs/…_reference/checkpoint-final.tar` |

### `train/`: learning.

| Functionality | Location | Legacy source |
|---|---|---|
| CLI + training loop (rl-agents `Evaluation.train`, explicit `sim_seed`), warm-start from a checkpoint | `train.py` | `train.py: main/train` |
| DQN hyper-parameters (γ, replay, target update, batch, exploration), number of episodes, seed | `train.json` | `default_config.json["agent"]` minus `model`, + `train_episodes` |
| Per-episode CSV logging + periodic plot refresh | `training_tracker.py` | `exp7/src/training_tracker.py` |

### `evaluate/`: measuring.

| Functionality | Location | Legacy source |
|---|---|---|
| CLI: evaluate a checkpoint **or** `--policy random`; seeded episodes; `--random-spawn`; optional `policy_frequency` override | `evaluate.py` | `train.py: run_episodes/evaluate_agent`, `experiments/1_no_policy` |
| Summary + per-destination (and per-entry) statistics; writes `episodes.csv` + `summary.json` | `report.py` | `train.py: evaluate_agent` |
| Episodes, first seed (`seed_base`), number of demo episodes | `evaluate.json` | `default_config.json` `eval_episodes`, `demo_episodes` |

### `visualize/`: looking.

| Functionality | Location | Legacy source |
|---|---|---|
| Training-progress Plotly HTML | `plotting.py` | `exp7/src/plotting.py` |
| Record demo MP4s with attention + Q-value overlay (into the run dir, never deletes) | `demo.py` | `train.py: demo` |
| Live pygame window with attention overlay | `viewer.py` | `train.py: visualize_agent` |

### `debug/`: inspecting.

| Functionality | Location | Legacy source |
|---|---|---|
| Per-step trace of an episode: observation, Q-values, action, reward, outcome, attention weights → `.npz` | `trace.py` | new (also produces the golden files for regression tests) |

### `common/`: shared plumbing.

| Functionality | Location | Legacy source |
|---|---|---|
| Load + **deep-merge** `env.json`, `model_conf.json`, `train.json`, `evaluate.json` and CLI overrides; save the resolved config to the run dir | `config.py` | `train.py: load_config` |
| Timestamped run directories under `runs/` | `run_dir.py` | `train.py: make_run_dir` |
| `episode_outcome(info) -> arrived/crashed/stall`, `destination_of(env)` | `outcomes.py` | 4 duplicated copies |
| `run_episode(policy, env, seed) -> EpisodeResult` (the one act/step loop) | `rollout.py` | 3 duplicated copies |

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
| rl-agents @ `84df15e` | `DQNAgent`, `EgoAttentionNetwork`, ε-greedy, replay, `Evaluation` trainer, attention graphics | 4 patches applied inline by `setup.sh` |
| gymnasium 1.2.3, torch 2.10, plotly, pygame, moviepy, tensorboard | infrastructure | none |

## Entry points

```bash
python -m src.train.train   [--episodes N] [--seed S] [--init-from CKPT] [--set key=value ...]
python -m src.evaluate.evaluate --checkpoint CKPT | --policy random  [--episodes N] [--random-spawn]
python -m src.visualize.demo    --checkpoint CKPT [--episodes N]
python -m src.visualize.viewer  --checkpoint CKPT
python -m src.debug.trace       --checkpoint CKPT --seed S
pytest                      # fast suite (unit + functional, minutes)
pytest -m slow              # long regression runs
```
