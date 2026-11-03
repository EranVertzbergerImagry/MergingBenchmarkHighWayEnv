# Usage: all commands and options

Run from the repository root with `source venv/bin/activate`. Every command prints its options with `--help`.
All outputs go to `runs/` (git-ignored).

## How configuration works

The defaults live in four JSON files:

| File | Section | Contents |
|---|---|---|
| `src/simulation/env.json` | `env.*` | traffic, rewards, `duration` (s), `policy_frequency` (Hz), observation, action, `spawn_entry` |
| `src/models/model_conf.json` | `agent.model.*` | network architecture |
| `src/train/train.json` | `description`, `agent.*`, `train.*` | DQN hyper-parameters, exploration, device, episodes, seed |
| `src/evaluate/evaluate.json` | `evaluate.*` | `episodes`, `seed_base`, `demo_episodes` |

Every command accepts `--set KEY.PATH=VALUE` (repeatable), which changes any existing key for that run only. Values are
JSON (`5`, `0.99`, `null`, `true`, `[0, 4.5, 9]`); anything else is taken as a string. `train` and `evaluate` also accept
`--config FILE.json` with a partial config to merge. A misspelled key is an error, not silently ignored.
The resolved config is saved as `config.json` in every run's output folder.

Frequently changed keys:

| Key | Default | Meaning |
|---|---|---|
| `env.policy_frequency` | `1` | decisions per second. Keep `env.simulation_frequency` (15) divisible by it: 1, 3, 5, 15 |
| `env.duration` | `13` | episode length in **seconds** (13 s = 13 steps at 1 Hz, 65 steps at 5 Hz) |
| `env.spawn_entry` | `0` | ego entry arm 0–3 (0 = south), `null` = random each episode (same as `--random-spawn`) |
| `env.initial_vehicle_count`, `env.spawn_probability` | `10`, `0.6` | traffic density |
| `env.collision_reward`, `env.high_speed_reward`, `env.arrived_reward` | `-5`, `1`, `1` | reward weights |
| `agent.gamma` | `0.95` | discount factor |
| `agent.optimizer.lr` | `5e-4` | learning rate |
| `agent.exploration.tau` | `15000` | ε-greedy decay time constant (in steps) |
| `agent.device` | `cuda:best` | `cpu` to force CPU |
| `evaluate.episodes`, `evaluate.seed_base` | `1000`, `0` | evaluation size and first seed (episode *i* uses seed `seed_base + i`) |
| `evaluate.demo_episodes` | `10` | number of demo videos |

## Commands

### Train: `python -m src.train.train`

Trains, then (by default) evaluates `checkpoint-final.tar` with `evaluate.json` settings and records demo videos, all
under `runs/training/<timestamp>_<description>/`.

| Option | Meaning |
|---|---|
| `--episodes N` | training episodes (default 10000) |
| `--seed S` | seed for env, `random`, `numpy`, `torch` (default 0) |
| `--init-from CKPT` | warm-start from a checkpoint (weights + optimizer state) |
| `--display` | show the simulation while training (slow) |
| `--no-evaluate`, `--no-demo` | skip the end-of-training evaluation / videos |
| `--config FILE`, `--set K=V` | config overrides (see above) |

Run folder: `config.json`, `episodes.csv`, `training_progress.html` (auto-refreshes), `checkpoint-*.tar`, TensorBoard
`events.*` (`tensorboard --logdir runs/training`), `evaluation/`, `videos/`.

### Evaluate: `python -m src.evaluate.evaluate`

One of `--reference`, `--checkpoint CKPT` or `--policy random` is required. Seeded, so the same command always gives the
same numbers.

| Option | Meaning |
|---|---|
| `--reference` | the reference model `src/models/checkpoints/exp7_reference.tar` |
| `--checkpoint CKPT` | any checkpoint `.tar` |
| `--policy random` | uniform-random baseline |
| `--episodes N`, `--seed-base S` | number of episodes (default 1000), first seed (default 0) |
| `--random-spawn` | random entry arm instead of south |
| `--policy-frequency HZ` | shortcut for `--set env.policy_frequency=HZ` |
| `--verbose` | print every episode |
| `--out DIR` | output folder (default `runs/evaluations/<timestamp>_<checkpoint name>/`) |
| `--config FILE`, `--set K=V` | config overrides |

Output: `episodes.csv` (one row per episode), `summary.json` (overall, per destination, per entry), `config.json`.

### Demo videos: `python -m src.visualize.demo`

MP4s with the attention lines and Q-value panel.

| Option | Meaning |
|---|---|
| `--checkpoint CKPT` | default: the reference model |
| `--episodes N` | default 10 |
| `--seed-base S` | seed the episodes (default unseeded: different every time) |
| `--random-spawn` | random entry arm |
| `--out DIR` | default `runs/demos/<timestamp>_<checkpoint name>/`; existing files are never deleted |
| `--set K=V` | config overrides |

### Live viewer: `python -m src.visualize.viewer`

Pygame window with the attention overlay. Same options as the demo, without `--out` (default 3 episodes).

### Debug trace: `python -m src.debug.trace --seed S`

Step-by-step table of one episode: action, Q-values, reward, three most-attended vehicles.
Options: `--checkpoint CKPT`, `--random-spawn`, `--out FILE.npz` (save all arrays), `--set K=V`.

## Recipes

**Evaluate and record videos at 5 Hz with a model trained at 1 Hz** (the zero-shot test from experiment 8):

```bash
CKPT=runs/training/<your run>/checkpoint-final.tar      # or use --reference instead of --checkpoint
python -m src.evaluate.evaluate --checkpoint $CKPT --policy-frequency 5
python -m src.visualize.demo    --checkpoint $CKPT --set env.policy_frequency=5 --episodes 10 --seed-base 0
python -m src.visualize.viewer  --checkpoint $CKPT --set env.policy_frequency=5
```

`env.duration` stays 13 s, so a 5 Hz episode has 65 decisions. Compare against the same command without the frequency
option (1 Hz) on the same seeds. Compare arrive / crash / stall, **not** average reward: at 5 Hz the per-step
speed reward is collected 5× as often, so returns are about 5× larger. Note: experiment 8's 5 Hz numbers came from a **4-agent** multi-agent setup, which
this codebase doesn't include. These commands are the single-agent equivalent.

**Train at 5 Hz** (earlier attempts: `documentation/archive/HighLevelDepiction.md`):

```bash
python -m src.train.train --set env.policy_frequency=5 --set agent.gamma=0.99 --set env.high_speed_reward=0.5 \
                          --set description=train_5hz
```

γ 0.99 at 5 Hz discounts over the same horizon in seconds as γ 0.95 at 1 Hz. The high-speed reward is collected 5×
as often, so it usually needs scaling down.

**Fine-tune from an existing model**:

```bash
python -m src.train.train --init-from src/models/checkpoints/exp7_reference.tar --episodes 2000 \
                          --set agent.optimizer.lr=5e-5 --set agent.exploration.temperature=0.05
```

**Random-spawn evaluation (all four entries)**: `python -m src.evaluate.evaluate --reference --random-spawn`.
`summary.json` then also breaks results down per entry.
