# Intersection RL: Ego-Attention DQN at an Unsignalized Intersection

Reinforcement learning for the **longitudinal control** (slower / keep / faster) of an autonomous vehicle crossing an
unsignalized 4-way intersection in dense traffic, using [highway-env](https://github.com/Farama-Foundation/HighwayEnv)
and [rl-agents](https://github.com/eleurent/rl-agents).

The policy is a DQN with an **ego-attention network** (Leurent & Mercat, *Social Attention for Autonomous
Decision-Making in Dense Traffic*, 2019). It sees up to 15 vehicles in an **ego-centric frame**, plus the direction of a
**randomly drawn exit** (left, straight or right).

| 1000 episodes | Random policy | This model |
|---|---:|---:|
| Crash | 29.9 % | **7.0 %** |
| Arrive | 26.8 % | **63.0 %** |

Details and clips: [`documentation/performance_documentation/RESULTS.MD`](documentation/performance_documentation/RESULTS.MD).
How earlier attempts (experiments 1–10) led here: [`documentation/archive/HighLevelDepiction.md`](documentation/archive/HighLevelDepiction.md).

## Setup

```bash
./setup.sh                # venv/, pinned dependencies, rl-agents + compatibility patches, editable install
source venv/bin/activate
```

The trained reference model isn't versioned (only its sha256 is). Put it at `src/models/checkpoints/exp7_reference.tar`.

## Usage

```bash
# Train (10 000 episodes ≈ 2 h on GPU), then evaluate 1000 episodes and record 10 demo videos
python -m src.train.train
python -m src.train.train --episodes 500 --seed 3 --set agent.gamma=0.99
python -m src.train.train --init-from src/models/checkpoints/exp7_reference.tar --set agent.optimizer.lr=5e-5

# Evaluate (seeded, repeatable)
python -m src.evaluate.evaluate --reference
python -m src.evaluate.evaluate --checkpoint runs/training/<run>/checkpoint-final.tar --random-spawn
python -m src.evaluate.evaluate --policy random

# Look
python -m src.visualize.demo   --checkpoint <ckpt.tar> --episodes 5    # MP4 with attention + Q-value overlay
python -m src.visualize.viewer --checkpoint <ckpt.tar>                 # live pygame window
python -m src.debug.trace      --checkpoint <ckpt.tar> --seed 12       # step table: action, Q-values, attention
```

All commands, options and recipes (e.g. evaluating at 5 Hz): [`documentation/USAGE.MD`](documentation/USAGE.MD).

Every command writes to `runs/` (git-ignored). Configuration lives in four JSON files (`src/simulation/env.json`,
`src/models/model_conf.json`, `src/train/train.json`, `src/evaluate/evaluate.json`). Any value can be overridden with
`--set key.path=value` or `--config overrides.json`.

## Code structure

```
src/
  simulation/   intersection env (random entry/exit), ego-centric observation wrapper, env factory
  models/       DQN + EgoAttentionNetwork construction, checkpoints (+ sha256)
  train/        training loop, seeding, per-episode logging
  evaluate/     seeded evaluation of a checkpoint or the random policy, statistics
  visualize/    training plot, demo videos, live viewer
  debug/        per-step episode trace
  common/       config, run dirs, outcome classification, the episode loop
tests/          unit + functional tests, golden regression data
documentation/  structure, results, testing, migration history
```

Full description: [`documentation/CODE_STRUCTURE.MD`](documentation/CODE_STRUCTURE.MD).

## Testing

```bash
pytest                 # ~2 min
pytest --run-slow      # + 1000-episode regression, ~7 min
```

See [`documentation/TESTING.MD`](documentation/TESTING.MD), including the full re-training acceptance check.
