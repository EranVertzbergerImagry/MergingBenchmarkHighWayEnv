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
| `src/train/algos/<algo>.json` | see below | continuous-action profiles: `sac`, `td3`, `ppo` |

**Algorithm profiles (continuous target-speed agents).** `--algo sac|td3|ppo` loads `src/train/algos/<algo>.json`,
which *replaces* `env.action` (with the continuous target-speed action), `agent.*` (SB3 algorithm, `device`, `n_envs`,
`policy`, `hyperparameters`, TD3 `action_noise`; `agent.model` stays `model_conf.json`), `train.*` and `description`.
The rest of the env is unchanged, so only the action interface differs from the DQN. `--set` is applied after the
profile, e.g. `--set agent.hyperparameters.learning_rate=1e-4`.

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

### Train a continuous agent: `python -m src.train.train_continuous --algo sac|td3|ppo`

SAC / TD3 / PPO (Stable-Baselines3) on the same ego-attention encoder. The action `u ∈ [−1, 1]` sets the ego's target
speed `(u + 1) · 4.5` m/s (−1 → 0, 0 → 4.5, +1 → 9), tracked by the same controller as the DQN's ego. Afterwards
(by default) `checkpoint-final.zip` is evaluated with `evaluate.json` settings, like the DQN.

| Option | Meaning |
|---|---|
| `--algo A` | required: `sac`, `td3` or `ppo` |
| `--steps N` | environment steps (default `train.total_timesteps` = 300 000) |
| `--seed S` | seed for `random`, `numpy`, `torch`, SB3 and the envs (env *i* gets `S + i`) (default 0) |
| `--n-envs N` | parallel envs (profile: 1 for SAC/TD3, 16 subprocess envs for PPO) |
| `--device D` | `auto` (GPU if available; SAC/TD3 default), `cpu` (PPO default), `cuda` |
| `--torch-threads N` | limit torch CPU threads (for several runs at once) |
| `--init-from CKPT` | warm-start from a `.zip` of the same algorithm (step counter continues) |
| `--out DIR` | run folder (default `runs/training/<timestamp>_<algo>_speed_v1_seed-<NN>/`) |
| `--no-evaluate` | skip the end-of-training evaluation |
| `--config FILE`, `--set K=V` | config overrides (after the profile) |

`train.*` keys: `total_timesteps`, `seed`, `vec_env` (`dummy` / `subproc`), `eval_interval` (10 000 steps),
`eval_episodes` (100), `eval_seed_base` (10 000: development seeds, disjoint from the final evaluation's 0..999),
`checkpoint_interval` (50 000), `plot_interval`, `evaluate_on_end`.

Run folder: `config.json`, `manifest.json` (git commit + dirty flag, package versions, device, seed, steps, wall time),
`episodes.csv` (per training episode: outcome, reward and each reward component, mean speed and target speed,
`mean_abs_du` = action chatter, `saturation` = share of |u| ≥ 0.99), `eval_curve.csv` (deterministic evaluation every
`eval_interval` steps), `training_progress.html`, `tb/` (TensorBoard: SB3 losses / entropy, `episode/*`, `eval/*`),
`checkpoint-<steps>.zip`, `checkpoint-best.zip` (best `eval_curve` return), `checkpoint-final.zip` (each with `.sha256`),
`evaluation/`, `videos/` (demo episodes on seeds `evaluate.seed_base + i`; skip with `--no-demo`). The debug trace
doesn't support continuous agents yet.

### Training matrix: `python -m src.train.run_matrix`

Runs `train_continuous` for every (algorithm, seed) as parallel processes, each with its own log.

| Option | Meaning |
|---|---|
| `--algos A [A ...]`, `--seeds 1-5` (or `1 2 5`) | the matrix |
| `--steps N` | steps per run (default: the profile's) |
| `--max-parallel K` | runs at the same time (default 3). PPO already uses 16 env processes per run |
| `--torch-threads N` | torch / OpenMP threads per run (default CPU count / K, at most 4). When running several matrices at once, set it explicitly: the default only knows about its own matrix |
| `--set K=V` | passed to every run; the key must exist in every chosen profile |
| `--out DIR`, `--name NAME` | matrix folder (default `runs/matrix/<timestamp>_<NAME>/`, NAME = `step1`) |
| `--resume DIR` | rerun what didn't finish, with the saved arguments; finished runs are skipped, unfinished ones renamed `<run>.incomplete-<k>` (never deleted) |
| `--dry-run` | print the commands only |

Matrix folder: one run folder and one `.log` per job, `matrix.json` (arguments), `matrix_summary.csv` (status and final
evaluation per run), `matrix_summary.json` (mean ± std over seeds per algorithm).

### Evaluate: `python -m src.evaluate.evaluate`

One of `--reference`, `--checkpoint CKPT` or `--policy random` is required. Seeded, so the same command always gives the
same numbers.

| Option | Meaning |
|---|---|
| `--reference` | the reference model `src/models/checkpoints/exp7_reference.tar` |
| `--checkpoint CKPT` | any checkpoint: `.tar` (DQN) or `.zip` (SAC / TD3 / PPO; the algorithm is read from the run's `config.json`) |
| `--policy random` | uniform-random baseline (with `--algo sac`: uniform-random continuous action) |
| `--algo A` | algorithm profile, if it can't be read from the checkpoint's run folder |
| `--episodes N`, `--seed-base S` | number of episodes (default 1000), first seed (default 0) |
| `--random-spawn` | random entry arm instead of south |
| `--policy-frequency HZ` | shortcut for `--set env.policy_frequency=HZ` |
| `--verbose` | print every episode |
| `--out DIR` | output folder (default `runs/evaluations/<timestamp>_<checkpoint name>/`) |
| `--config FILE`, `--set K=V` | config overrides |

Output: `episodes.csv` (one row per episode), `summary.json` (overall, per destination, per entry), `config.json`.

### Demo videos: `python -m src.visualize.demo`

MP4s, 1200×600: the scene with the attention lines (one colour per head, width = weight) on the left; on the right the
Q-value strips (DQN) or, for SAC / TD3 / PPO, a time plot of the policy's reference speed and the ego's actual speed
over the episode (with the DQN's three levels 0 / 4.5 / 9 m/s as faint guides, and a live readout of t, v_ref, v, u).
Videos recorded with `SDL_VIDEODRIVER=dummy` (as in the tests) are black; record with a display.

| Option | Meaning |
|---|---|
| `--checkpoint CKPT` | `.tar` or `.zip` (default: the reference model) |
| `--algo A` | only if the algorithm can't be read from the checkpoint's run folder |
| `--episodes N` | default 10 |
| `--seed-base S` | seed the episodes (default unseeded: different every time) |
| `--random-spawn` | random entry arm |
| `--out DIR` | default `runs/demos/<timestamp>_<checkpoint name>/`; existing files are never deleted |
| `--set K=V` | config overrides |

### Live viewer: `python -m src.visualize.viewer`

Pygame window with the attention overlay. Same options as the demo, without `--out` (default 3 episodes).

### Behaviour metrics: `python -m src.evaluate.behaviour`

`--reference` or `--checkpoint CKPT` (`.tar` / `.zip`), `--episodes N` (300), `--seed-base S` (0), `--out DIR`.
Runs seeded episodes and records the reference speed at every decision and the ego speed at 15 Hz. Reports the
reference-speed histogram, % of decisions at the DQN's three levels, reference changes per episode, saturation,
|acceleration| and |jerk| RMS / P95 / P99, hard-braking share, mean speed, time to arrive → `behaviour.json`,
`behaviour.npz`.

### Step-1 report data: `python -m src.evaluate.step1_report`

`--matrix DIR` (a `run_matrix` folder), `--dqn-eval DIR`, `--dqn-dev-eval DIR`, `--dqn-behaviour DIR`, `--out DIR`.
Computes the behaviour metrics of every run's final checkpoint (cached in `<run>/behaviour/`) and writes
`results.json` and the figures `learning_curves.png`, `final_outcomes.png`, `ref_speed_hist.png`,
`speed_traces.png`.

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
