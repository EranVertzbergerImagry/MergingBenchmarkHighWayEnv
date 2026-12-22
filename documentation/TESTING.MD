# Testing

All commands run from the repository root with the venv active:

```bash
./setup.sh                    # once (add --clean to rebuild venv/ from scratch)
source venv/bin/activate
```

## Prerequisite: the reference checkpoint

Many tests need the experiment-7 reference model at `src/models/checkpoints/exp7_reference.tar`. It is **not in git**;
only its sha256 (`src/models/checkpoints/exp7_reference.tar.sha256`) is. If it's missing, copy it there (or point to
it with `EXP7_CHECKPOINT=/path/to/file.tar`). Tests that need it **skip** when it's absent and **fail** when its sha256
doesn't match.

## 1. Fast suite (about 4–5 minutes)

```bash
pytest
```

Expected: `159 passed, 1 skipped` in about 4–5 minutes (the skipped one is the slow test below).

| File | What it checks |
|---|---|
| `tests/functional/test_simulation_golden.py` | Env contract (shapes, ego-centric ego row, ≤ 13 steps); 20 scripted-action episodes reproduce the recorded observations, rewards and outcomes exactly |
| `tests/functional/test_policy_golden.py` | Reference model: 30 episodes reproduce recorded Q-values and actions; 200-episode evaluation and 100-episode random baseline reproduce recorded per-episode results and summary tables |
| `tests/functional/test_training.py` | 40-episode seeded CPU training produces every artifact and **bit-identical** `episodes.csv` and weights; checkpoint save/load round-trip |
| `tests/functional/test_visualization.py` | Demo MP4 (1200×600, scene + Q-value panel); live viewer runs (headless) |
| `tests/unit/test_wrapper.py` | Ego-centric transform: recorded input/output pairs, heading invariance, distances preserved, absent rows untouched |
| `tests/unit/test_simulation.py` | Spawn entry / destination rules, env config, reward = parent `IntersectionEnv` reward, env id works from any directory |
| `tests/unit/test_modular_reward.py` | Reward calculator cases (speed 6.9/7/8/9/12, collision, arrival, off-road, normalisation); old vs. modular env replay identical actions over 50 seeds (south + random entry) with exactly equal observations, ego positions, rewards, flags, `info["rewards"]` and returns |
| `tests/unit/test_reward_timeline.py` | Demo reward timeline: `discounted_returns` hand values, component extraction (with / without proximity, baseline env), end-of-transition time alignment at 1 and 5 Hz, trace/replay parity and mismatch detection, shared time axis, symlog ticks, panel drawing (empty, one-step, full), two-pass `record_demo` for SAC, explicit seeds |
| `tests/unit/test_proximity_reward.py` | Proximity penalty: formula cases (ahead/behind/head-on/perpendicular/tangential), exp/quadratic scaling, min-not-sum, rigid-motion invariance, footprint clearance, invalid data, parameter validation, terminal gating, normalisation order, frequency scaling, disabled parity and enabled reward delta in the env |
| `tests/unit/test_config.py` | Config files reproduce the reference config, deep merge, `--set`, unknown keys rejected, run dirs, CLI flags |
| `tests/unit/test_outcomes.py`, `test_report.py` | Outcome classification; evaluation statistics and output files |
| `tests/unit/test_models_and_runs.py` | Seeded random evaluation, checksum verification, warm start, demo never deletes files |
| `tests/unit/test_tracker_plotting.py` | Training CSV logging and plot generation |
| `tests/functional/test_continuous_equivalence.py` | Continuous target-speed action: replaying the DQN's target speeds (u = −1/0/+1) reproduces 20 dense-traffic discrete episodes **bit for bit** |
| `tests/functional/test_continuous_training.py` | `train_continuous` for SAC / TD3 / PPO (128 CPU steps): all artifacts, **bit-identical** repeat runs (episodes, eval curve, weights), warm start, `.zip` evaluation (algorithm inferred, same output format as the DQN), random continuous baseline, `run_matrix` planning / summary / end-to-end run + resume |
| `tests/unit/test_continuous_action.py` | Box action space, symmetric mapping to 0–9 m/s, clipping and invalid input, ego is an `MDPVehicle` (no auto-yield), controller tracks any target, no reversing, every exit reachable, reward unchanged, DQN path untouched |
| `tests/unit/test_encoder.py` | Ego-attention feature extractor: shapes, permutation invariance, absent vehicles ignored, gradients, **identical to the reference DQN's trunk** with its weights |
| `tests/unit/test_ppo_common.py`, `test_ppo_v3.py`, `test_ppo_v4.py` | PPO profiles: naming / matrix / checkpoint inference, `policy_class`, linear learning-rate schedule, squashed-Gaussian policy math (bounded actions, exact log-probs, save / load / resume), state-dependent std, diagnostics callbacks |
| `tests/unit/test_sb3_agents.py` | SAC / TD3 / PPO construction (separate encoders, profile hyper-parameters, `[64, 64]` heads), `act` bounds and determinism, seeded reproducibility, `.zip` + checksum round trip, runs through `run_evaluation` |
| `tests/unit/test_config_profiles.py` | `load_config(algo=...)`: default unchanged, only `env.action` differs from the DQN env, shared action / encoder across profiles, `--set` after the profile |
| `tests/unit/test_episode_stats.py` | Per-episode statistics wrapper: reward and component sums, action statistics, route, discrete actions |

"Recorded" means the golden files in `tests/golden/data/`, captured from the **pre-migration** experiment-7 code.
Passing these tests means the migrated code behaves exactly like the original.

Useful variants:

```bash
pytest tests/unit                      # unit tests only (~10 s)
pytest -k golden -v                    # just the golden regressions
pytest -x                              # stop at the first failure
```

## 2. Slow suite (about 7 minutes in total)

```bash
pytest --run-slow
```

Adds one test: 1000 seeded episodes of the reference model, statistically compared (two-sample test, 95 %) with the
published 7 % crash / 63 % arrive. Expected: `160 passed`.

## 3. Full re-training check (about 2 hours on GPU)

This checks that training from scratch still produces a model comparable to the reference one. It can't be compared
exactly: the reference run was unseeded and trained on GPU.

```bash
nohup python -m src.train.train --set description=retrain > runs/retrain.log 2>&1 &
tail -f runs/retrain.log                  # Ctrl+C stops following, not training
```

Watch progress live: open `runs/training/<timestamp>_retrain/training_progress.html` (auto-refreshes) or run
`tensorboard --logdir runs/training`.

When it finishes, the run directory contains `checkpoint-final.tar`, `evaluation/summary.json` (1000 seeded episodes,
seeds 0–999) and `videos/` (10 demo episodes). For an apples-to-apples comparison, evaluate the reference model on the
same seeds:

```bash
python -m src.evaluate.evaluate --reference              # seeds 0..999, same as the end-of-training evaluation
```

**What to expect.** The **training curve** is the reliable comparison: per 1000-episode block it should match the
reference run's within a few points (table in `performance_documentation/RESULTS.MD`: return about 6 after 5000
episodes, crash about 15 %, arrive about 67 % with exploration on). The **final greedy evaluation** varies noticeably
from run to run, because the last weights snapshot can land anywhere on the cautious ↔ aggressive trade-off.

Measured on 2026-11-02 (seeds 0–999):

| | Arrive | Crash | Stall | Training blocks 4001–10000: crash / arrive |
|---|---:|---:|---:|---|
| Reference model | 65 % | 8.6 % | 26 % | 14.4–17.1 % / 65.1–69.8 % |
| Retrain with this code (seed 0) | 68 % | 17.4 % | 14 % | 15.7–17.6 % / 66.2–69.7 % |

The training curves matched, while the final policies differ in caution: similar return, more crashes, fewer stalls.
Treat a retrain as OK when arrive ≥ 58 % and its training curve matches. A crash rate far from the reference's needs a
second seed (`--seed 1`) or evaluating earlier checkpoints (`checkpoint-8000.tar`, `checkpoint-9000.tar`) before
concluding anything.

## 4. Manual CLI smoke checks (about 1 minute)

```bash
export SDL_VIDEODRIVER=dummy           # omit to see the viewer window
python -m src.evaluate.evaluate --reference --episodes 20
python -m src.evaluate.evaluate --policy random --episodes 20 --random-spawn
python -m src.visualize.demo --episodes 2 --seed-base 5
python -m src.visualize.viewer --episodes 1
python -m src.debug.trace --seed 12
python -m src.train.train --episodes 5 --set evaluate.episodes=10 --set evaluate.demo_episodes=1 --set description=smoke
```

Everything writes under `runs/` (git-ignored).

## When a golden test fails

- **You didn't mean to change behaviour.** It's a regression: the failing assertion names the episode
  (e.g. `south/7`) and field (obs, rewards, actions, q, …). `python -m src.debug.trace --seed 7` shows that episode
  step by step.
- **You changed behaviour on purpose** (env, reward, observation, network, training procedure). Re-record, review,
  and commit the new goldens with the change:

  ```bash
  python tests/golden/record_golden.py            # all, ~2 min; or --only env_traces policy_traces ...
  pytest
  git add tests/golden/data && git commit
  ```

## Determinism notes

- Tests force `device: cpu`. CPU and GPU give different (each reproducible) training results, so goldens are CPU-only.
- Evaluation episode *i* uses env seed `seed_base + i`; training seeds `random`, `numpy`, `torch` and the env from
  `train.seed`.
- highway-env replaces `env.action_space` with a new, unseeded object on every reset. To sample random actions
  reproducibly, seed and keep one space object (see `src/evaluate/evaluate.py: run_evaluation`).
